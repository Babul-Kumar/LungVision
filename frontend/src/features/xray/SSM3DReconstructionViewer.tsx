import React, { useEffect, useRef, useState, useCallback } from 'react';
import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { OBJLoader } from 'three/examples/jsm/loaders/OBJLoader.js';
import {
  RotateCcw,
  Camera,
  Play,
  Pause,
  Sliders,
  Grid,
  Layers,
  Flame,
  Maximize2,
  Minimize2,
} from 'lucide-react';
import { Button } from '@/components/common/Button';
import { HeatmapLegendBadge } from '@/components/common/HeatmapLegendBadge';
import { MeshTopologyAudit, ReconstructionProvenance } from '@/types/reconstruction';
import { applyGradCamVertexColors } from '@/utils/heatmap3d';
import {
  AnatomicalCameraPreset,
  cancelCameraTransition,
  computeCameraPresetPose,
  createCameraTransitionState,
  formatAnatomicalViewLabel,
  scheduleCameraTransition,
  stepCameraTransition,
  triggerCanvasPngSnapshot,
} from '@/utils/threeCameraAnimator';

type ColorThemeId = 'bilateral' | 'pleura' | 'platinum';

const COLOR_THEME_PALETTES: Record<
  ColorThemeId,
  {
    leftWire: number;
    leftFill: number;
    leftRgb: [number, number, number];
    rightWire: number;
    rightFill: number;
    rightRgb: [number, number, number];
  }
> = {
  bilateral: {
    leftWire: 0x38bdf8,
    leftFill: 0x0284c7,
    leftRgb: [0.01, 0.52, 0.78],
    rightWire: 0xfbbf24,
    rightFill: 0xd97706,
    rightRgb: [0.85, 0.47, 0.02],
  },
  pleura: {
    leftWire: 0xfb7185,
    leftFill: 0xe11d48,
    leftRgb: [0.88, 0.11, 0.28],
    rightWire: 0xfda4af,
    rightFill: 0xbe123c,
    rightRgb: [0.75, 0.07, 0.24],
  },
  platinum: {
    leftWire: 0xe2e8f0,
    leftFill: 0x94a3b8,
    leftRgb: [0.58, 0.64, 0.72],
    rightWire: 0xcbd5e1,
    rightFill: 0x64748b,
    rightRgb: [0.39, 0.45, 0.55],
  },
};

interface SSM3DReconstructionViewerProps {
  objData?: string | null;
  vertices?: number[][] | null;
  faces?: number[][] | null;
  leftLungMesh?: {
    vertices?: number[][];
    faces?: number[][];
    vertex_count?: number;
    face_count?: number;
    topology_audit?: MeshTopologyAudit;
  } | null;
  rightLungMesh?: {
    vertices?: number[][];
    faces?: number[][];
    vertex_count?: number;
    face_count?: number;
    topology_audit?: MeshTopologyAudit;
  } | null;
  volumetry?: {
    total_lung_volume_ml: number;
    left_lung_ml: number;
    right_lung_ml: number;
    symmetry_ratio?: number;
  } | null;
  referenceVertices?: number[][] | null;
  referenceFaces?: number[][] | null;
  vertexErrors?: number[] | null;
  uncertainties?: number[] | null;
  cardiacMesh?: {
    vertex_count?: number;
    face_count?: number;
    volume_ml?: number;
    cardiothoracic_ratio?: number;
    vertices?: number[][];
    faces?: number[][];
  } | null;
  landmarks?: Record<string, [number, number, number]>;
  onExportObj?: () => void;
  isExporting?: boolean;
  initialMode?: 'live' | 'reference';
  referenceModelData?: any;
  showModeToggle?: boolean;
  meshVerificationStatus?: string;
  topologyAudit?: MeshTopologyAudit | null;
  provenance?: ReconstructionProvenance | null;
  selectedStructure?: 'bilateral' | 'left_lung' | 'right_lung';
  onSelectStructure?: (structure: 'bilateral' | 'left_lung' | 'right_lung') => void;
  gradCamHeatmap2d?: number[][] | null;
  gradCamDiseaseLabel?: string | null;
}

export const SSM3DReconstructionViewer: React.FC<SSM3DReconstructionViewerProps> = ({
  objData,
  vertices,
  faces,
  leftLungMesh,
  rightLungMesh,
  cardiacMesh,
  selectedStructure,
  onSelectStructure,
  gradCamHeatmap2d,
  gradCamDiseaseLabel,
}) => {
  const wrapperRef = useRef<HTMLDivElement>(null);
  const mountRef = useRef<HTMLDivElement>(null);
  const [isFullscreen, setIsFullscreen] = useState(false);

  // Structure isolation state
  const [internalStructure, setInternalStructure] = useState<'bilateral' | 'left_lung' | 'right_lung'>('bilateral');
  const activeStructure = selectedStructure || internalStructure;

  // Visualization & Inspection States:
  // Phase 3B APPROVED ARCHITECTURE:
  // Dual-View SSM defaults to WIREFRAME + TRANSLUCENT INNER SURFACE
  const [wireframe, setWireframe] = useState<boolean>(true);
  const [showTranslucentSurface, setShowTranslucentSurface] = useState<boolean>(true);
  const [showHeart, setShowHeart] = useState<boolean>(false);
  const [showControlsDrawer, setShowControlsDrawer] = useState<boolean>(false);
  const [show3dGradCam, setShow3dGradCam] = useState<boolean>(true);

  useEffect(() => {
    if (gradCamHeatmap2d && gradCamHeatmap2d.length > 0) {
      setShow3dGradCam(true);
    }
  }, [gradCamHeatmap2d]);

  // Compartment Opacities (Subtle Translucent Volume)
  const [leftOpacity, setLeftOpacity] = useState<number>(0.28);
  const [rightOpacity, setRightOpacity] = useState<number>(0.28);
  const [showLeftLung, setShowLeftLung] = useState<boolean>(true);
  const [showRightLung, setShowRightLung] = useState<boolean>(true);

  const [colorMode, setColorMode] = useState<ColorThemeId>('bilateral');
  const [isAutoRotating, setIsAutoRotating] = useState<boolean>(false);
  const [activeViewName, setActiveViewName] = useState<string>('3D Oblique');
  const [vertexCount, setVertexCount] = useState<number>(0);
  const [faceCount, setFaceCount] = useState<number>(0);

  // Three.js References
  const sceneRef = useRef<THREE.Scene | null>(null);
  const rendererRef = useRef<THREE.WebGLRenderer | null>(null);
  const cameraRef = useRef<THREE.PerspectiveCamera | null>(null);
  const controlsRef = useRef<OrbitControls | null>(null);
  const meshGroupRef = useRef<THREE.Group | null>(null);
  const cardiacGroupRef = useRef<THREE.Group | null>(null);
  const leftLungGroupRef = useRef<THREE.Group | null>(null);
  const rightLungGroupRef = useRef<THREE.Group | null>(null);
  const polarGridRef = useRef<THREE.PolarGridHelper | null>(null);
  const cameraTransitionRef = useRef(createCameraTransitionState());
  const animFrameIdRef = useRef<number | null>(null);
  const isAutoRotatingRef = useRef(false);

  useEffect(() => {
    isAutoRotatingRef.current = isAutoRotating;
  }, [isAutoRotating]);

  // Compute anatomical view label based on camera position
  const updateViewLabel = useCallback(() => {
    if (!cameraRef.current) return;
    const newLabel = formatAnatomicalViewLabel(cameraRef.current.position);
    setActiveViewName((prev) => (prev !== newLabel ? newLabel : prev));
  }, []);

  // 1. Initialize Three.js Scene, Camera, Controls, Scientific Lighting
  useEffect(() => {
    const container = mountRef.current;
    if (!container) return;

    const width = container.clientWidth || 600;
    const height = container.clientHeight || 450;

    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x070d1e);
    scene.fog = new THREE.FogExp2(0x070d1e, 0.00038);
    sceneRef.current = scene;

    // Camera setup with Z-up Craniocaudal orientation and three-quarter perspective
    const camera = new THREE.PerspectiveCamera(45, width / height, 1, 5000);
    camera.position.set(0, -520, 180);
    camera.up.set(0, 0, 1);
    cameraRef.current = camera;

    const renderer = new THREE.WebGLRenderer({
      antialias: true,
      alpha: true,
      preserveDrawingBuffer: true,
    });
    renderer.setSize(width, height);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.18;
    rendererRef.current = renderer;

    container.appendChild(renderer.domElement);

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.06;
    controls.maxDistance = 3500;
    controls.minDistance = 40;
    controls.target.set(0, 0, 0);
    const handleControlStart = () => cancelCameraTransition(cameraTransitionRef.current);
    controls.addEventListener('change', updateViewLabel);
    controls.addEventListener('start', handleControlStart);
    controlsRef.current = controls;

    // Subtle spatial orientation floor
    const polarGrid = new THREE.PolarGridHelper(240, 8, 4, 48, 0x1e3a5f, 0x0f172a);
    polarGrid.rotation.x = Math.PI / 2;
    polarGrid.position.set(0, 0, -145);
    if (Array.isArray(polarGrid.material)) {
      polarGrid.material.forEach((m) => {
        m.transparent = true;
        m.opacity = 0.28;
      });
    } else {
      polarGrid.material.transparent = true;
      polarGrid.material.opacity = 0.28;
    }
    scene.add(polarGrid);
    polarGridRef.current = polarGrid;

    // Scientific Laboratory Lighting Rig
    const hemiLight = new THREE.HemisphereLight(0x38bdf8, 0x070d1e, 0.78);
    scene.add(hemiLight);

    const ambientLight = new THREE.AmbientLight(0xffffff, 0.52);
    scene.add(ambientLight);

    const dirKeyLight = new THREE.DirectionalLight(0x38bdf8, 1.15);
    dirKeyLight.position.set(250, -400, 350);
    scene.add(dirKeyLight);

    const dirFillLight = new THREE.DirectionalLight(0xf59e0b, 0.85);
    dirFillLight.position.set(-250, 400, -150);
    scene.add(dirFillLight);

    // Mesh Groups
    const meshGroup = new THREE.Group();
    scene.add(meshGroup);
    meshGroupRef.current = meshGroup;

    const cardiacGroup = new THREE.Group();
    scene.add(cardiacGroup);
    cardiacGroupRef.current = cardiacGroup;

    // Animation Loop
    const animate = (now: number) => {
      animFrameIdRef.current = requestAnimationFrame(animate);
      if (isAutoRotatingRef.current && meshGroupRef.current) {
        meshGroupRef.current.rotation.z += 0.005;
        if (cardiacGroupRef.current) cardiacGroupRef.current.rotation.z += 0.005;
      }
      stepCameraTransition(cameraTransitionRef.current, camera, controls, now);
      controls.update();
      renderer.render(scene, camera);
    };
    animFrameIdRef.current = requestAnimationFrame(animate);

    // Robust Resize Handling
    const handleResize = () => {
      if (!container || !rendererRef.current || !cameraRef.current) return;
      const w = container.clientWidth;
      const h = container.clientHeight;
      if (w <= 0 || h <= 0) return;
      cameraRef.current.aspect = w / h;
      cameraRef.current.updateProjectionMatrix();
      rendererRef.current.setSize(w, h);
    };

    const resizeObserver = new ResizeObserver(handleResize);
    resizeObserver.observe(container);

    // WebGL Context Loss Recovery
    const handleContextLost = (e: Event) => {
      e.preventDefault();
      console.warn('SSM WebGL context lost; preserving state.');
    };
    const handleContextRestored = () => {
      console.info('SSM WebGL context restored.');
    };
    renderer.domElement.addEventListener('webglcontextlost', handleContextLost, false);
    renderer.domElement.addEventListener('webglcontextrestored', handleContextRestored, false);

    return () => {
      resizeObserver.disconnect();
      if (animFrameIdRef.current) {
        cancelAnimationFrame(animFrameIdRef.current);
      }
      controls.removeEventListener('change', updateViewLabel);
      controls.removeEventListener('start', handleControlStart);
      controls.dispose();
      if (polarGridRef.current) {
        polarGridRef.current.geometry.dispose();
        if (Array.isArray(polarGridRef.current.material)) {
          polarGridRef.current.material.forEach((m) => m.dispose());
        } else {
          polarGridRef.current.material.dispose();
        }
        polarGridRef.current = null;
      }

      const disposeTree = (obj: THREE.Object3D) => {
        obj.traverse((child) => {
          if ((child as THREE.Mesh).isMesh) {
            const m = child as THREE.Mesh;
            if (m.geometry) m.geometry.dispose();
            if (Array.isArray(m.material)) {
              m.material.forEach((mat) => mat.dispose());
            } else if (m.material) {
              m.material.dispose();
            }
          }
        });
      };

      if (meshGroupRef.current) disposeTree(meshGroupRef.current);
      if (cardiacGroupRef.current) disposeTree(cardiacGroupRef.current);

      renderer.domElement.removeEventListener('webglcontextlost', handleContextLost);
      renderer.domElement.removeEventListener('webglcontextrestored', handleContextRestored);
      renderer.dispose();
      if (renderer.domElement.parentNode) {
        renderer.domElement.parentNode.removeChild(renderer.domElement);
      }
    };
  }, [updateViewLabel]);

  // 2. Build or Update SSM Research Surface & Wireframe Geometry
  useEffect(() => {
    if (!meshGroupRef.current) return;

    // Clear previous meshes with deep disposal
    const clearGroup = (grp: THREE.Group | null) => {
      if (!grp) return;
      while (grp.children.length > 0) {
        const child = grp.children[0];
        child.traverse((node) => {
          if ((node as THREE.Mesh).isMesh) {
            const m = node as THREE.Mesh;
            if (m.geometry) m.geometry.dispose();
            if (Array.isArray(m.material)) {
              m.material.forEach((mat) => mat.dispose());
            } else if (m.material) {
              m.material.dispose();
            }
          }
        });
        grp.remove(child);
      }
    };

    clearGroup(meshGroupRef.current);
    clearGroup(cardiacGroupRef.current);

    const palette = COLOR_THEME_PALETTES[colorMode] || COLOR_THEME_PALETTES.bilateral;
    const leftWireframeMat = new THREE.MeshBasicMaterial({
      color: palette.leftWire,
      wireframe: true,
      transparent: true,
      opacity: 0.85,
    });

    const hasHeatmap = Boolean(show3dGradCam && gradCamHeatmap2d && gradCamHeatmap2d.length > 0);
    const leftTranslucentMat = new THREE.MeshStandardMaterial({
      color: hasHeatmap ? 0xffffff : palette.leftFill,
      vertexColors: hasHeatmap,
      roughness: 0.36,
      metalness: 0.10,
      transparent: true,
      opacity: hasHeatmap ? Math.max(leftOpacity, 0.58) : Math.max(leftOpacity, 0.12),
      side: THREE.DoubleSide,
      depthWrite: hasHeatmap,
    });

    const rightWireframeMat = new THREE.MeshBasicMaterial({
      color: palette.rightWire,
      wireframe: true,
      transparent: true,
      opacity: 0.85,
    });

    const rightTranslucentMat = new THREE.MeshStandardMaterial({
      color: hasHeatmap ? 0xffffff : palette.rightFill,
      vertexColors: hasHeatmap,
      roughness: 0.36,
      metalness: 0.10,
      transparent: true,
      opacity: hasHeatmap ? Math.max(rightOpacity, 0.58) : Math.max(rightOpacity, 0.12),
      side: THREE.DoubleSide,
      depthWrite: hasHeatmap,
    });

    // Helper to add dual-layer (wireframe + translucent surface) to a parent group
    const addDualLayerMesh = (
      parent: THREE.Group,
      geo: THREE.BufferGeometry,
      wireframeMat: THREE.Material,
      translucentMat: THREE.Material,
      visible: boolean,
      name: string
    ): THREE.Group => {
      const containerGroup = new THREE.Group();
      containerGroup.name = name;
      containerGroup.visible = visible;

      // 1. Translucent Surface Underneath
      if (showTranslucentSurface) {
        const surfaceMesh = new THREE.Mesh(geo, translucentMat);
        surfaceMesh.name = `${name}_surface`;
        containerGroup.add(surfaceMesh);
      }

      // 2. Fine Triangular Wireframe on Top
      if (wireframe || !showTranslucentSurface) {
        const wireMesh = new THREE.Mesh(geo, wireframeMat);
        wireMesh.name = `${name}_wireframe`;
        containerGroup.add(wireMesh);
      }

      parent.add(containerGroup);
      return containerGroup;
    };

    // CASE A: Direct OBJ payload
    if (objData) {
      const loader = new OBJLoader();
      try {
        const obj = loader.parse(objData);
        let totalVerts = 0;
        let totalFaces = 0;

        obj.traverse((child) => {
          if ((child as THREE.Mesh).isMesh) {
            const mesh = child as THREE.Mesh;
            const nameLower = (mesh.name || '').toLowerCase();
            const isLeft = nameLower.includes('lung_3') || nameLower.includes('left');
            const isRight = nameLower.includes('lung_4') || nameLower.includes('right');

            const wireMat = isLeft ? leftWireframeMat : rightWireframeMat;
            const transMat = isLeft ? leftTranslucentMat : rightTranslucentMat;
            const vis = isLeft ? showLeftLung : isRight ? showRightLung : true;

            mesh.geometry.computeVertexNormals();
            totalVerts += mesh.geometry.attributes.position.count;
            if (mesh.geometry.index) {
              totalFaces += mesh.geometry.index.count / 3;
            }

            const cGroup = addDualLayerMesh(meshGroupRef.current!, mesh.geometry, wireMat, transMat, vis, mesh.name || 'SSM_Organ');
            if (isLeft) leftLungGroupRef.current = cGroup;
            else if (isRight) rightLungGroupRef.current = cGroup;
          }
        });

        setVertexCount(totalVerts);
        setFaceCount(totalFaces || 14758);

        const box = new THREE.Box3().setFromObject(meshGroupRef.current);
        const center = box.getCenter(new THREE.Vector3());
        meshGroupRef.current.position.sub(center);
        meshGroupRef.current.rotation.z = 0;
      } catch (err) {
        console.error('Failed to parse SSM OBJ in 3D viewer:', err);
      }
    } else if ((leftLungMesh?.vertices && rightLungMesh?.vertices) || (vertices && faces)) {
      // CASE B: Parametric SSM Mesh Buffers (Left and Right Lungs)
      let leftVerts: number[][] = [];
      let leftFaces: number[][] = [];
      let rightVerts: number[][] = [];
      let rightFaces: number[][] = [];

      if (leftLungMesh?.vertices && rightLungMesh?.vertices) {
        leftVerts = leftLungMesh.vertices;
        leftFaces = leftLungMesh.faces || [];
        rightVerts = rightLungMesh.vertices;
        rightFaces = rightLungMesh.faces || [];
      } else if (vertices && faces) {
        if (vertices.length === 14302) {
          // Authoritative 14,302-vertex anatomical partitioning
          leftVerts = vertices.slice(0, 7171);
          leftFaces = faces.slice(0, 14374);
          rightVerts = vertices.slice(7171);
          rightFaces = faces.slice(14374).map((f) => [f[0] - 7171, f[1] - 7171, f[2] - 7171]);
        } else {
          // General partitioning based on anatomical LPS coordinate convention (X > 0 is Left, X <= 0 is Right)
          const lIndices: number[] = [];
          const rIndices: number[] = [];
          const oldToNewL = new Map<number, number>();
          const oldToNewR = new Map<number, number>();

          vertices.forEach((v, idx) => {
            if (v[0] > 0) {
              oldToNewL.set(idx, lIndices.length);
              lIndices.push(idx);
            } else {
              oldToNewR.set(idx, rIndices.length);
              rIndices.push(idx);
            }
          });

          leftVerts = lIndices.map((i) => vertices[i]);
          rightVerts = rIndices.map((i) => vertices[i]);

          faces.forEach((f) => {
            if (oldToNewL.has(f[0]) && oldToNewL.has(f[1]) && oldToNewL.has(f[2])) {
              leftFaces.push([oldToNewL.get(f[0])!, oldToNewL.get(f[1])!, oldToNewL.get(f[2])!]);
            } else if (oldToNewR.has(f[0]) && oldToNewR.has(f[1]) && oldToNewR.has(f[2])) {
              rightFaces.push([oldToNewR.get(f[0])!, oldToNewR.get(f[1])!, oldToNewR.get(f[2])!]);
            }
          });
        }
      }

      const buildGeo = (verts: number[][], fcs: number[][]) => {
        const g = new THREE.BufferGeometry();
        const pos = new Float32Array(verts.length * 3);
        for (let i = 0; i < verts.length; i++) {
          pos[i * 3] = verts[i][0];
          pos[i * 3 + 1] = verts[i][1];
          pos[i * 3 + 2] = verts[i][2];
        }
        g.setAttribute('position', new THREE.BufferAttribute(pos, 3));
        const idx: number[] = [];
        for (let f = 0; f < fcs.length; f++) {
          idx.push(fcs[f][0], fcs[f][1], fcs[f][2]);
        }
        g.setIndex(idx);
        g.computeVertexNormals();
        g.computeBoundingBox();
        return g;
      };

      const leftGeo = leftVerts.length > 0 ? buildGeo(leftVerts, leftFaces) : null;
      const rightGeo = rightVerts.length > 0 ? buildGeo(rightVerts, rightFaces) : null;

      if (hasHeatmap && gradCamHeatmap2d && (leftGeo || rightGeo)) {
        const combined = new THREE.Box3();
        if (leftGeo?.boundingBox) combined.union(leftGeo.boundingBox);
        if (rightGeo?.boundingBox) combined.union(rightGeo.boundingBox);
        const globalBounds = !combined.isEmpty()
          ? {
              minX: combined.min.x,
              maxX: combined.max.x,
              minY: combined.min.y,
              maxY: combined.max.y,
              minZ: combined.min.z,
              maxZ: combined.max.z,
            }
          : undefined;
        if (leftGeo) {
          applyGradCamVertexColors(leftGeo, gradCamHeatmap2d, {
            flipHorizontal: false,
            baseRgb: palette.leftRgb,
            globalBounds,
          });
        }
        if (rightGeo) {
          applyGradCamVertexColors(rightGeo, gradCamHeatmap2d, {
            flipHorizontal: false,
            baseRgb: palette.rightRgb,
            globalBounds,
          });
        }
      }

      // Build Left Lung Geometry
      if (leftGeo) {
        leftLungGroupRef.current = addDualLayerMesh(
          meshGroupRef.current,
          leftGeo,
          leftWireframeMat,
          leftTranslucentMat,
          showLeftLung,
          'SSM_Left_Lung'
        );
      }

      // Build Right Lung Geometry
      if (rightGeo) {
        rightLungGroupRef.current = addDualLayerMesh(
          meshGroupRef.current,
          rightGeo,
          rightWireframeMat,
          rightTranslucentMat,
          showRightLung,
          'SSM_Right_Lung'
        );
      }

      // Optional Cardiac Silhouette Mesh
      if (cardiacMesh?.vertices && cardiacMesh?.faces && showHeart && cardiacGroupRef.current) {
        const cGeo = new THREE.BufferGeometry();
        const cPos = new Float32Array(cardiacMesh.vertices.length * 3);
        for (let i = 0; i < cardiacMesh.vertices.length; i++) {
          cPos[i * 3] = cardiacMesh.vertices[i][0];
          cPos[i * 3 + 1] = cardiacMesh.vertices[i][1];
          cPos[i * 3 + 2] = cardiacMesh.vertices[i][2];
        }
        cGeo.setAttribute('position', new THREE.BufferAttribute(cPos, 3));
        const cIdx: number[] = [];
        for (let f = 0; f < cardiacMesh.faces.length; f++) {
          cIdx.push(cardiacMesh.faces[f][0], cardiacMesh.faces[f][1], cardiacMesh.faces[f][2]);
        }
        cGeo.setIndex(cIdx);
        cGeo.computeVertexNormals();

        const cWireMat = new THREE.MeshBasicMaterial({ color: 0xf43f5e, wireframe: true, transparent: true, opacity: 0.80 });
        const cTransMat = new THREE.MeshStandardMaterial({ color: 0x9f1239, transparent: true, opacity: 0.25, side: THREE.DoubleSide });

        addDualLayerMesh(cardiacGroupRef.current, cGeo, cWireMat, cTransMat, true, 'SSM_Cardiac_Silhouette');
      }

      const totalV = leftVerts.length + rightVerts.length;
      const totalF = leftFaces.length + rightFaces.length;
      setVertexCount(totalV);
      setFaceCount(totalF);

      // Center geometry around origin
      const box = new THREE.Box3().setFromObject(meshGroupRef.current);
      const center = box.getCenter(new THREE.Vector3());
      meshGroupRef.current.position.sub(center);
      meshGroupRef.current.rotation.z = 0;

      if (cardiacGroupRef.current) {
        cardiacGroupRef.current.position.copy(meshGroupRef.current.position);
      }
    }
  }, [
    objData,
    vertices,
    faces,
    leftLungMesh,
    rightLungMesh,
    wireframe,
    showTranslucentSurface,
    showLeftLung,
    showRightLung,
    showHeart,
    leftOpacity,
    rightOpacity,
    colorMode,
    cardiacMesh,
    show3dGradCam,
    gradCamHeatmap2d,
  ]);

  // Instant Scene-Level Organ Isolation when activeStructure changes
  useEffect(() => {
    const isBilateral = activeStructure === 'bilateral';
    const isLeft = isBilateral || activeStructure === 'left_lung';
    const isRight = isBilateral || activeStructure === 'right_lung';

    if (leftLungGroupRef.current) {
      leftLungGroupRef.current.visible = isLeft;
    }
    if (rightLungGroupRef.current) {
      rightLungGroupRef.current.visible = isRight;
    }
  }, [activeStructure]);

  useEffect(() => {
    const onFsChange = () => {
      setIsFullscreen(Boolean(document.fullscreenElement === wrapperRef.current));
    };
    document.addEventListener('fullscreenchange', onFsChange);
    return () => document.removeEventListener('fullscreenchange', onFsChange);
  }, []);

  const handleToggleFullscreen = () => {
    const el = wrapperRef.current;
    if (!el) return;
    if (document.fullscreenElement === el) {
      document.exitFullscreen?.().catch(() => {});
    } else {
      el.requestFullscreen?.().catch(() => {});
    }
  };

  // Smoothly animate camera onto anatomical preset
  const setAnatomicalView = (view: AnatomicalCameraPreset) => {
    if (!cameraRef.current || !controlsRef.current) return;
    const pose = computeCameraPresetPose(view, 520, new THREE.Vector3(0, 0, 0), 0.35);
    scheduleCameraTransition(
      cameraTransitionRef.current,
      cameraRef.current,
      controlsRef.current,
      pose.position,
      pose.up,
      pose.target,
      380
    );
    updateViewLabel();
  };

  const handleExportSnapshot = () => {
    triggerCanvasPngSnapshot(rendererRef.current, `lungvision_ssm_wireframe_${Date.now()}.png`);
  };

  return (
    <div
      ref={wrapperRef}
      className="relative group w-full h-full min-h-[460px] rounded-xl overflow-hidden border border-slate-800 bg-[#070d1e] shadow-2xl"
    >
      <div ref={mountRef} className="w-full h-full three-canvas-container" />

      {/* Compact Top Left Floating HUD Badge */}
      <div className="absolute top-3 left-3 flex flex-col gap-1.5 z-20 pointer-events-none">
        <div
          className="flex items-center gap-2 bg-slate-900/90 backdrop-blur-md px-3 py-1.5 rounded-lg border border-cyan-500/40 text-xs text-cyan-100 shadow-lg"
          title={`${vertexCount.toLocaleString()} vertices · ${faceCount.toLocaleString()} facets (20-mode SSM)`}
        >
          <span className="w-2 h-2 rounded-full bg-cyan-400 animate-pulse" />
          <span className="font-semibold text-white">3D Lung Shape Model</span>
          <span className="text-[10px] font-mono text-cyan-300">
            {(vertexCount / 1000).toFixed(1)}k pts
          </span>
        </div>

        {show3dGradCam && gradCamHeatmap2d && gradCamHeatmap2d.length > 0 && (
          <HeatmapLegendBadge diseaseLabel={gradCamDiseaseLabel} />
        )}
      </div>

      {/* Top Right Floating Toolbar */}
      <div className="absolute top-3 right-3 flex flex-wrap items-center justify-end gap-1.5 max-w-[calc(100%-1.5rem)] bg-slate-900/90 backdrop-blur-md p-1.5 rounded-lg border border-slate-700 shadow-lg z-20">
        {gradCamHeatmap2d && gradCamHeatmap2d.length > 0 && (
          <button
            onClick={() => setShow3dGradCam((prev) => !prev)}
            className={`px-2 py-1 rounded text-[11px] font-mono transition-all flex items-center gap-1.5 ${
              show3dGradCam
                ? 'bg-rose-600 text-white font-bold shadow-xs border border-rose-400'
                : 'bg-slate-800 text-slate-400 hover:text-slate-200 border border-slate-700'
            }`}
            title="Show/Hide 2D Grad-CAM Attention projected onto the 3D lungs"
          >
            <Flame className="w-3.5 h-3.5" />
            <span>3D AI Map</span>
          </button>
        )}
        <div className="flex items-center gap-1 border-r border-slate-700 pr-1.5 text-[10px] font-mono">
          {[
            { id: 'bilateral', label: 'Both' },
            { id: 'left_lung', label: 'Left' },
            { id: 'right_lung', label: 'Right' },
          ].map((item) => (
            <button
              key={item.id}
              onClick={() => {
                setInternalStructure(item.id as any);
                onSelectStructure?.(item.id as any);
              }}
              className={`px-2 py-1 rounded transition-colors ${
                activeStructure === item.id
                  ? 'bg-cyan-600 text-white font-bold shadow-xs'
                  : 'bg-slate-800 text-slate-400 hover:text-white'
              }`}
              title={`Isolate ${item.label} lung`}
            >
              {item.label}
            </button>
          ))}
        </div>

        <button
          onClick={() => setWireframe((prev) => !prev)}
          className={`px-2 py-1 rounded text-[11px] font-mono transition-all flex items-center gap-1.5 ${
            wireframe
              ? 'bg-cyan-600/90 text-white font-bold shadow-xs border border-cyan-400'
              : 'bg-slate-800 text-slate-400 hover:text-slate-200 border border-slate-700'
          }`}
          title="Toggle Wireframe Mesh Edges"
        >
          <Grid className="w-3.5 h-3.5" />
          <span>Wireframe</span>
        </button>

        <button
          onClick={() => setShowTranslucentSurface((prev) => !prev)}
          className={`px-2 py-1 rounded text-[11px] font-mono transition-all flex items-center gap-1.5 ${
            showTranslucentSurface
              ? 'bg-amber-600/90 text-white font-bold shadow-xs border border-amber-400'
              : 'bg-slate-800 text-slate-400 hover:text-slate-200 border border-slate-700'
          }`}
          title="Toggle Translucent Inner Lung Surface"
        >
          <Layers className="w-3.5 h-3.5" />
          <span>Surface</span>
        </button>

        <div className="flex items-center gap-0.5 border-l border-slate-700 pl-1.5 text-[10px] font-mono">
          {(['AP', 'PA', 'RL', 'LL', 'SI'] as const).map((view) => (
            <button
              key={view}
              onClick={() => setAnatomicalView(view)}
              className="px-1.5 py-1 rounded hover:bg-slate-800 text-slate-300 hover:text-cyan-300 transition-colors"
              title={`Glide camera to ${view} view`}
            >
              {view}
            </button>
          ))}
        </div>

        <Button
          variant="ghost"
          size="sm"
          className={`p-1.5 h-auto transition-colors ${
            isAutoRotating ? 'text-cyan-300 bg-cyan-950/60 font-semibold' : 'text-slate-400 hover:text-white'
          }`}
          onClick={() => setIsAutoRotating((prev) => !prev)}
          title={isAutoRotating ? 'Pause 360° Turntable' : 'Start 360° Turntable'}
        >
          {isAutoRotating ? <Pause className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5" />}
        </Button>

        <Button
          variant="ghost"
          size="sm"
          className="text-slate-400 hover:text-cyan-300 p-1.5 h-auto transition-colors"
          onClick={handleExportSnapshot}
          title="Save 3D Snapshot (PNG)"
        >
          <Camera className="w-3.5 h-3.5" />
        </Button>

        <Button
          variant="ghost"
          size="sm"
          className="text-slate-400 hover:text-white p-1.5 h-auto transition-colors"
          onClick={() => setAnatomicalView('OBLIQUE')}
          title="Reset Camera View"
        >
          <RotateCcw className="w-3.5 h-3.5" />
        </Button>

        <Button
          variant="ghost"
          size="sm"
          className="text-slate-400 hover:text-white p-1.5 h-auto transition-colors"
          onClick={handleToggleFullscreen}
          title={isFullscreen ? 'Exit Fullscreen' : 'Fullscreen 3D Viewport'}
        >
          {isFullscreen ? <Minimize2 className="w-3.5 h-3.5" /> : <Maximize2 className="w-3.5 h-3.5" />}
        </Button>

        <Button
          variant="ghost"
          size="sm"
          className={`p-1.5 h-auto transition-colors ${
            showControlsDrawer ? 'text-amber-400 bg-amber-950/40' : 'text-slate-400 hover:text-white'
          }`}
          onClick={() => setShowControlsDrawer((prev) => !prev)}
          title="Appearance Themes & Opacity"
        >
          <Sliders className="w-3.5 h-3.5" />
        </Button>
      </div>

      {/* Floating Parameters Drawer */}
      {showControlsDrawer && (
        <div className="absolute top-16 right-3 z-30 w-72 bg-slate-900/95 backdrop-blur-md p-3.5 rounded-xl border border-slate-700 text-xs shadow-2xl space-y-3 text-slate-200 animate-panel-enter">
          <div className="font-semibold text-white border-b border-slate-700 pb-1.5 flex items-center justify-between">
            <span className="flex items-center gap-1.5 text-cyan-300">
              <Sliders className="w-3.5 h-3.5" />
              <span>3D Appearance Controls</span>
            </span>
            <button
              onClick={() => setShowControlsDrawer(false)}
              className="text-slate-400 hover:text-white text-xs"
            >
              ✕
            </button>
          </div>

          <div className="space-y-1.5 bg-slate-800/60 p-2.5 rounded-lg border border-slate-700">
            <div className="flex items-center justify-between">
              <label className="flex items-center gap-1.5 cursor-pointer font-medium text-cyan-300">
                <input
                  type="checkbox"
                  checked={showLeftLung}
                  onChange={(e) => setShowLeftLung(e.target.checked)}
                  className="rounded text-cyan-600 focus:ring-0"
                />
                Left Lung Opacity
              </label>
              <span className="font-mono text-[11px] text-slate-300">{Math.round(leftOpacity * 100)}%</span>
            </div>
            <input
              type="range"
              min="0.05"
              max="0.80"
              step="0.05"
              value={leftOpacity}
              onChange={(e) => setLeftOpacity(parseFloat(e.target.value))}
              className="w-full accent-cyan-500 cursor-pointer h-1.5 bg-slate-700 rounded-lg"
            />
          </div>

          <div className="space-y-1.5 bg-slate-800/60 p-2.5 rounded-lg border border-slate-700">
            <div className="flex items-center justify-between">
              <label className="flex items-center gap-1.5 cursor-pointer font-medium text-amber-300">
                <input
                  type="checkbox"
                  checked={showRightLung}
                  onChange={(e) => setShowRightLung(e.target.checked)}
                  className="rounded text-amber-600 focus:ring-0"
                />
                Right Lung Opacity
              </label>
              <span className="font-mono text-[11px] text-slate-300">{Math.round(rightOpacity * 100)}%</span>
            </div>
            <input
              type="range"
              min="0.05"
              max="0.80"
              step="0.05"
              value={rightOpacity}
              onChange={(e) => setRightOpacity(parseFloat(e.target.value))}
              className="w-full accent-amber-500 cursor-pointer h-1.5 bg-slate-700 rounded-lg"
            />
          </div>

          <div className="flex items-center justify-between pt-1 text-slate-300">
            <label className="flex items-center gap-1.5 cursor-pointer">
              <input
                type="checkbox"
                checked={showHeart}
                onChange={(e) => setShowHeart(e.target.checked)}
                className="rounded text-rose-600 focus:ring-0"
              />
              Heart Silhouette
            </label>
            <span className="text-[10px] text-slate-400 font-mono">
              {cardiacMesh ? 'Available' : 'N/A'}
            </span>
          </div>

          <div className="pt-2 border-t border-slate-700">
            <label className="block text-[11px] text-slate-400 mb-1">Color Mode</label>
            <select
              value={colorMode}
              onChange={(e) => setColorMode(e.target.value as ColorThemeId)}
              className="w-full bg-slate-800 border border-slate-700 text-slate-200 rounded px-2 py-1 text-xs"
            >
              <option value="bilateral">Bilateral (Cyan &amp; Amber)</option>
              <option value="pleura">Visceral Pleura (Rose)</option>
              <option value="platinum">Clinical Bone Silver</option>
            </select>
          </div>
        </div>
      )}

      {/* Bottom Orbit Guide & Active View */}
      <div className="absolute bottom-3 left-3 right-3 flex items-center justify-between pointer-events-none z-20 font-mono">
        <div className="bg-slate-900/85 backdrop-blur-md px-2.5 py-1 rounded text-[10px] text-slate-300 border border-slate-700 shadow-xs opacity-0 group-hover:opacity-100 transition-opacity duration-200">
          Left Drag: Rotate · Right Drag: Pan · Scroll: Zoom
        </div>

        <div className="text-[10px] text-cyan-300 bg-slate-900/90 backdrop-blur-md px-2.5 py-1 rounded border border-cyan-500/40 flex items-center gap-1.5 shadow-xs font-semibold ml-auto">
          <span className="w-1.5 h-1.5 rounded-full bg-cyan-400" />
          <span>{activeViewName.toUpperCase()}</span>
        </div>
      </div>
    </div>
  );
};
