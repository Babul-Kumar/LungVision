import React, { useEffect, useRef, useState, useCallback } from 'react';
import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { OBJLoader } from 'three/examples/jsm/loaders/OBJLoader.js';
import { CTAnnotationItem } from '@/types/ct';
import { ctApi } from '@/services/api/ctApi';
import { CoordinateTransformService } from '@/services/coordinates/CoordinateTransformService';
import {
  RefreshCw,
  RotateCcw,
  Camera,
  Play,
  Pause,
  Crosshair,
  Grid,
  Eye,
  EyeOff,
  Flame,
  Scissors,
  Maximize2,
  Minimize2,
} from 'lucide-react';
import { Button } from '@/components/common/Button';
import { HeatmapLegendBadge } from '@/components/common/HeatmapLegendBadge';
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

interface ThreeMeshCanvasProps {
  scanId: string;
  structure: string;
  annotations: CTAnnotationItem[];
  selectedNoduleId?: string | null;
  onSelectNodule?: (noduleId: string) => void;
  gradCamHeatmap2d?: number[][] | null;
  gradCamDiseaseLabel?: string | null;
}

interface HoveredNoduleInfo {
  nodule: CTAnnotationItem;
  x: number;
  y: number;
}

export const ThreeMeshCanvas: React.FC<ThreeMeshCanvasProps> = ({
  scanId,
  structure,
  annotations,
  selectedNoduleId,
  onSelectNodule,
  gradCamHeatmap2d,
  gradCamDiseaseLabel,
}) => {
  const wrapperRef = useRef<HTMLDivElement>(null);
  const mountRef = useRef<HTMLDivElement>(null);
  const [isLoading, setIsLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [vertexCount, setVertexCount] = useState(0);
  const [isAutoRotating, setIsAutoRotating] = useState(false);
  const [activeViewName, setActiveViewName] = useState<string>('3D Oblique');
  const [hoveredNodule, setHoveredNodule] = useState<HoveredNoduleInfo | null>(null);
  const [isFullscreen, setIsFullscreen] = useState(false);

  // Visualization & Layer States
  const [showWireframeOverlay, setShowWireframeOverlay] = useState<boolean>(false);
  const [surfaceOpacity, setSurfaceOpacity] = useState<number>(0.95);
  const [showAnnotations, setShowAnnotations] = useState<boolean>(true);
  const [show3dGradCam, setShow3dGradCam] = useState<boolean>(true);
  const [cutawayEnabled, setCutawayEnabled] = useState<boolean>(false);
  const [cutawayFraction, setCutawayFraction] = useState<number>(0.35);

  useEffect(() => {
    if (gradCamHeatmap2d && gradCamHeatmap2d.length > 0) {
      setShow3dGradCam(true);
    }
  }, [gradCamHeatmap2d]);

  // References to preserve Three.js instances
  const sceneRef = useRef<THREE.Scene | null>(null);
  const rendererRef = useRef<THREE.WebGLRenderer | null>(null);
  const cameraRef = useRef<THREE.PerspectiveCamera | null>(null);
  const controlsRef = useRef<OrbitControls | null>(null);
  const rootGroupRef = useRef<THREE.Group | null>(null);

  // Layer Groups
  const anatomicalLayerRef = useRef<THREE.Group | null>(null);
  const annotationLayerRef = useRef<THREE.Group | null>(null);
  const crosshairGroupRef = useRef<THREE.Group | null>(null);

  // Discrete Organ Mesh References for Instant Scene-Level Isolation
  const leftLungRef = useRef<THREE.Mesh | null>(null);
  const rightLungRef = useRef<THREE.Mesh | null>(null);
  const heartRef = useRef<THREE.Mesh | null>(null);
  const airwayRef = useRef<THREE.Mesh | null>(null);

  const animFrameIdRef = useRef<number | null>(null);
  const isAutoRotatingRef = useRef(false);
  const cameraDistRef = useRef<number>(450);
  const meshCenterRef = useRef<THREE.Vector3>(new THREE.Vector3(0, 0, 0));
  const meshZRangeRef = useRef<{ minZ: number; maxZ: number }>({ minZ: -150, maxZ: 150 });
  const clipPlaneRef = useRef<THREE.Plane>(new THREE.Plane(new THREE.Vector3(0, 0, -1), 150));
  const polarGridRef = useRef<THREE.PolarGridHelper | null>(null);
  const cameraTransitionRef = useRef(createCameraTransitionState());
  const loadedMeshRef = useRef<THREE.Object3D | null>(null);
  const cachedScanIdRef = useRef<string | null>(null);

  // Stable references for props accessed inside canvas event listeners
  const annotationsRef = useRef<CTAnnotationItem[]>(annotations);
  useEffect(() => {
    annotationsRef.current = annotations;
  }, [annotations]);

  const onSelectNoduleRef = useRef<((noduleId: string) => void) | undefined>(onSelectNodule);
  useEffect(() => {
    onSelectNoduleRef.current = onSelectNodule;
  }, [onSelectNodule]);

  // Sync ref with state for animation loop
  useEffect(() => {
    isAutoRotatingRef.current = isAutoRotating;
  }, [isAutoRotating]);

  // Compute anatomical view label based on camera position
  const updateViewLabel = useCallback(() => {
    if (!cameraRef.current) return;
    const newLabel = formatAnatomicalViewLabel(cameraRef.current.position);
    setActiveViewName((prev) => (prev !== newLabel ? newLabel : prev));
  }, []);

  // Update Scene-Level Visibility Instantly (Zero Network Delay)
  const updateVisibilityAndCounts = useCallback((currentStructure: string) => {
    let count = 0;
    const isBilateral = currentStructure === 'lungs' || currentStructure === 'both_lungs' || currentStructure === 'bilateral';
    const isAll = currentStructure === 'all' || currentStructure === 'all_organs';
    const isHeart = currentStructure === 'heart' || currentStructure === 'cardiac';
    const isAirway = currentStructure === 'airways' || currentStructure === 'trachea';

    if (leftLungRef.current) {
      const isVis = isAll || isBilateral || currentStructure === 'left_lung' || currentStructure === 'lung_3';
      leftLungRef.current.visible = isVis;
      if (isVis && leftLungRef.current.geometry?.attributes?.position) {
        count += leftLungRef.current.geometry.attributes.position.count;
      }
    }

    if (rightLungRef.current) {
      const isVis = isAll || isBilateral || currentStructure === 'right_lung' || currentStructure === 'lung_4';
      rightLungRef.current.visible = isVis;
      if (isVis && rightLungRef.current.geometry?.attributes?.position) {
        count += rightLungRef.current.geometry.attributes.position.count;
      }
    }

    if (heartRef.current) {
      const isVis = isAll || isHeart;
      heartRef.current.visible = isVis;
      if (isVis && heartRef.current.geometry?.attributes?.position) {
        count += heartRef.current.geometry.attributes.position.count;
      }
    } else if (isHeart && anatomicalLayerRef.current) {
      // Lazy load heart geometry if not already attached
      ctApi.getMeshObj(scanId, 'heart', 2, true).then((heartObjText) => {
        const heartLoader = new OBJLoader();
        const parsed = heartLoader.parse(heartObjText);
        parsed.traverse((child) => {
          if ((child as THREE.Mesh).isMesh) {
            const hMesh = child as THREE.Mesh;
            hMesh.material = new THREE.MeshStandardMaterial({
              color: 0xbe123c, // Deep crimson burgundy for heart
              roughness: 0.32,
              metalness: 0.08,
              side: THREE.DoubleSide,
              depthWrite: true,
            });
            hMesh.geometry.computeVertexNormals();
            heartRef.current = hMesh;
            anatomicalLayerRef.current?.add(hMesh);
            if (hMesh.geometry?.attributes?.position) {
              setVertexCount(hMesh.geometry.attributes.position.count);
            }
            reframeCameraToStructure('heart');
          }
        });
      }).catch((e) => console.warn('Could not lazy-load heart mesh:', e));
    }

    if (airwayRef.current) {
      const isVis = isAll || currentStructure === 'airways' || currentStructure === 'trachea';
      airwayRef.current.visible = isVis;
      if (isVis && airwayRef.current.geometry?.attributes?.position) {
        count += airwayRef.current.geometry.attributes.position.count;
      }
    }

    // Pulmonary parenchymal nodule annotations must be hidden on isolated heart or airway views
    if (annotationLayerRef.current) {
      const isParenchymal = !isHeart && !isAirway;
      annotationLayerRef.current.visible = showAnnotations && isParenchymal;
    }

    setVertexCount(count);
  }, [scanId, showAnnotations]);

  // Reframes the Three.js camera to tightly and accurately frame the active anatomical structure
  const reframeCameraToStructure = useCallback((currentStructure: string) => {
    if (!cameraRef.current || !controlsRef.current) return;
    const camera = cameraRef.current;
    const controls = controlsRef.current;

    const isBilateral = currentStructure === 'lungs' || currentStructure === 'both_lungs' || currentStructure === 'bilateral';
    const isHeart = currentStructure === 'heart' || currentStructure === 'cardiac';
    const isAirway = currentStructure === 'airways' || currentStructure === 'trachea';
    const isLeft = currentStructure === 'left_lung' || currentStructure === 'lung_3';
    const isRight = currentStructure === 'right_lung' || currentStructure === 'lung_4';

    const targetBox = new THREE.Box3();
    let hasTarget = false;

    if (isHeart && heartRef.current && heartRef.current.visible) {
      targetBox.setFromObject(heartRef.current);
      hasTarget = true;
    } else if (isAirway && airwayRef.current && airwayRef.current.visible) {
      targetBox.setFromObject(airwayRef.current);
      hasTarget = true;
    } else if (isLeft && leftLungRef.current && leftLungRef.current.visible) {
      targetBox.setFromObject(leftLungRef.current);
      hasTarget = true;
    } else if (isRight && rightLungRef.current && rightLungRef.current.visible) {
      targetBox.setFromObject(rightLungRef.current);
      hasTarget = true;
    } else if (loadedMeshRef.current) {
      if (isBilateral) {
        if (leftLungRef.current && rightLungRef.current) {
          const b1 = new THREE.Box3().setFromObject(leftLungRef.current);
          const b2 = new THREE.Box3().setFromObject(rightLungRef.current);
          targetBox.union(b1);
          targetBox.union(b2);
          hasTarget = true;
        } else {
          targetBox.setFromObject(loadedMeshRef.current);
          hasTarget = true;
        }
      } else {
        targetBox.setFromObject(loadedMeshRef.current);
        hasTarget = true;
      }
    }

    if (!hasTarget || targetBox.isEmpty()) return;

    const center = targetBox.getCenter(new THREE.Vector3());
    const size = targetBox.getSize(new THREE.Vector3());
    const maxDim = Math.max(size.x, size.y, size.z, 20);
    const fov = camera.fov * (Math.PI / 180);
    // Perfect clinical camera distance ratio (fills ~70% of viewport without clipping)
    const targetDist = Math.max(Math.abs(maxDim / (2 * Math.tan(fov / 2))) * 1.35, 35);
    cameraDistRef.current = targetDist;

    controls.minDistance = 10;
    controls.maxDistance = Math.max(6000, targetDist * 5);

    camera.near = 1;
    camera.far = Math.max(12000, targetDist * 10);
    camera.updateProjectionMatrix();
    const pose = computeCameraPresetPose('OBLIQUE', targetDist, center, 0.42);
    scheduleCameraTransition(
      cameraTransitionRef.current,
      camera,
      controls,
      pose.position,
      pose.up,
      pose.target,
      380
    );
    updateViewLabel();
  }, [updateViewLabel]);

  // 1. Initialize Scene, Camera, Renderer, Controls
  useEffect(() => {
    const container = mountRef.current;
    if (!container) return;

    const width = Math.max(container.clientWidth || 600, 300);
    const height = Math.max(container.clientHeight || 450, 300);

    // Scene with Deep Clinical Imaging Canvas (#090314) & Depth Fog
    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x090314);
    scene.fog = new THREE.FogExp2(0x090314, 0.00042);
    sceneRef.current = scene;

    // Camera with broad clinical view bounds
    const camera = new THREE.PerspectiveCamera(45, width / height, 1, 25000);
    camera.position.set(0, -550, 220); // Standard anterior-oblique clinical view
    camera.up.set(0, 0, 1); // Z-axis pointing up (anatomical craniocaudal)
    cameraRef.current = camera;

    // Renderer with high-DPI, local clipping planes for axial slice cutaway, and snapshot buffer
    const renderer = new THREE.WebGLRenderer({
      antialias: true,
      alpha: true,
      preserveDrawingBuffer: true,
    });
    renderer.localClippingEnabled = true;
    renderer.setSize(width, height);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.22;
    rendererRef.current = renderer;

    container.appendChild(renderer.domElement);

    // Controls
    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.06;
    controls.maxDistance = 15000;
    controls.minDistance = 20;
    controls.target.set(0, 0, 0);
    const handleControlStart = () => cancelCameraTransition(cameraTransitionRef.current);
    controls.addEventListener('change', updateViewLabel);
    controls.addEventListener('start', handleControlStart);
    controlsRef.current = controls;

    // Subtle spatial polar orientation floor for 3D depth grounding
    const polarGrid = new THREE.PolarGridHelper(260, 8, 4, 48, 0x334155, 0x1e293b);
    polarGrid.rotation.x = Math.PI / 2;
    polarGrid.position.set(0, 0, -140);
    if (Array.isArray(polarGrid.material)) {
      polarGrid.material.forEach((m) => {
        m.transparent = true;
        m.opacity = 0.25;
      });
    } else {
      polarGrid.material.transparent = true;
      polarGrid.material.opacity = 0.25;
    }
    scene.add(polarGrid);
    polarGridRef.current = polarGrid;

    // Clinical Studio Lighting Rig for solid anatomical depth perception
    const hemiLight = new THREE.HemisphereLight(0xfffbeb, 0x090314, 0.85);
    scene.add(hemiLight);

    const ambientLight = new THREE.AmbientLight(0xffffff, 0.70);
    scene.add(ambientLight);

    const dirLight1 = new THREE.DirectionalLight(0xfffbeb, 1.30);
    dirLight1.position.set(300, -500, 500);
    scene.add(dirLight1);

    const dirLight2 = new THREE.DirectionalLight(0xe2e8f0, 0.90);
    dirLight2.position.set(-300, 500, -200);
    scene.add(dirLight2);

    const rimLight = new THREE.DirectionalLight(0xf59e0b, 0.70);
    rimLight.position.set(0, 500, 350);
    scene.add(rimLight);

    // Root group for anatomical registration & shared rotation
    const rootGroup = new THREE.Group();
    scene.add(rootGroup);
    rootGroupRef.current = rootGroup;

    // Layer 1: Anatomical Geometry Layer
    const anatomicalLayer = new THREE.Group();
    anatomicalLayer.name = 'AnatomicalGeometryLayer';
    rootGroup.add(anatomicalLayer);
    anatomicalLayerRef.current = anatomicalLayer;

    // Layer 2: Annotation Layer
    const annotationLayer = new THREE.Group();
    annotationLayer.name = 'AnnotationLayer';
    rootGroup.add(annotationLayer);
    annotationLayerRef.current = annotationLayer;

    // Layer 3: Crosshairs Group (inside Annotation Layer)
    const crosshairGroup = new THREE.Group();
    crosshairGroup.name = 'CrosshairGroup';
    annotationLayer.add(crosshairGroup);
    crosshairGroupRef.current = crosshairGroup;

    // Restore cached mesh if re-mounting
    if (loadedMeshRef.current) {
      anatomicalLayer.add(loadedMeshRef.current);
    }

    // Animation Loop
    const animate = (now: number) => {
      animFrameIdRef.current = requestAnimationFrame(animate);
      if (isAutoRotatingRef.current && rootGroupRef.current) {
        rootGroupRef.current.rotation.z += 0.006;
      }
      stepCameraTransition(cameraTransitionRef.current, camera, controls, now);
      controls.update();
      renderer.render(scene, camera);
    };
    animFrameIdRef.current = requestAnimationFrame(animate);

    // Resize Handler
    const handleResize = () => {
      if (!container || !rendererRef.current || !cameraRef.current) return;
      const w = container.clientWidth;
      const h = container.clientHeight;
      if (w <= 0 || h <= 0) return;
      cameraRef.current.aspect = w / h;
      cameraRef.current.updateProjectionMatrix();
      rendererRef.current.setSize(w, h);
    };

    // WebGL Context Loss Recovery
    const handleContextLost = (e: Event) => {
      e.preventDefault();
      console.warn('CT WebGL Context Lost; awaiting automatic restore.');
    };
    const handleContextRestored = () => {
      console.info('CT WebGL Context Restored.');
    };
    renderer.domElement.addEventListener('webglcontextlost', handleContextLost, false);
    renderer.domElement.addEventListener('webglcontextrestored', handleContextRestored, false);

    // Raycasting for nodule selection & hover
    const getIntersectedNodule = (e: MouseEvent): CTAnnotationItem | null => {
      if (!container || !rendererRef.current || !annotationLayerRef.current || !cameraRef.current) {
        return null;
      }
      const rect = container.getBoundingClientRect();
      const mouse = new THREE.Vector2(
        ((e.clientX - rect.left) / rect.width) * 2 - 1,
        -((e.clientY - rect.top) / rect.height) * 2 + 1
      );
      const raycaster = new THREE.Raycaster();
      raycaster.setFromCamera(mouse, cameraRef.current);
      const intersects = raycaster.intersectObjects(annotationLayerRef.current.children, true);
      for (const hit of intersects) {
        if (hit.object.userData?.noduleId) {
          const id = hit.object.userData.noduleId;
          return annotationsRef.current.find((a) => a.nodule_id === id) || null;
        }
      }
      return null;
    };

    const handleClick = (e: MouseEvent) => {
      const nodule = getIntersectedNodule(e);
      if (nodule && onSelectNoduleRef.current) {
        onSelectNoduleRef.current(nodule.nodule_id);
      }
    };

    let mouseMoveRaf: number | null = null;
    const handleMouseMove = (e: MouseEvent) => {
      if (mouseMoveRaf) return;
      mouseMoveRaf = requestAnimationFrame(() => {
        mouseMoveRaf = null;
        const nodule = getIntersectedNodule(e);
        if (nodule && container) {
          const rect = container.getBoundingClientRect();
          setHoveredNodule({
            nodule,
            x: e.clientX - rect.left,
            y: e.clientY - rect.top,
          });
        } else {
          setHoveredNodule((prev) => (prev !== null ? null : prev));
        }
      });
    };

    container.addEventListener('click', handleClick);
    container.addEventListener('mousemove', handleMouseMove);

    const resizeObserver = new ResizeObserver(handleResize);
    resizeObserver.observe(container);

    return () => {
      container.removeEventListener('click', handleClick);
      container.removeEventListener('mousemove', handleMouseMove);
      renderer.domElement.removeEventListener('webglcontextlost', handleContextLost);
      renderer.domElement.removeEventListener('webglcontextrestored', handleContextRestored);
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
      renderer.dispose();
      if (renderer.domElement.parentNode) {
        renderer.domElement.parentNode.removeChild(renderer.domElement);
      }
    };
  }, [updateViewLabel]);

  // 2. Fetch and Load CT Multi-Structure Mesh (Only when scanId changes)
  useEffect(() => {
    let isCancelled = false;

    if (!scanId) {
      setIsLoading(false);
      setVertexCount(0);
      if (anatomicalLayerRef.current) {
        while (anatomicalLayerRef.current.children.length > 0) {
          const child = anatomicalLayerRef.current.children[0] as THREE.Mesh;
          anatomicalLayerRef.current.remove(child);
          if (child.geometry) child.geometry.dispose();
          if (Array.isArray(child.material)) {
            child.material.forEach((m) => m.dispose());
          } else if (child.material) {
            child.material.dispose();
          }
        }
      }
      return;
    }

    // If scanId is already loaded and cached, perform instant visibility update
    if (cachedScanIdRef.current === scanId && loadedMeshRef.current) {
      updateVisibilityAndCounts(structure);
      return;
    }

    setIsLoading(true);
    setError(null);

    const loadMesh = async () => {
      try {
        // Request multi-organ OBJ containing all compartments to enable instantaneous client-side structure isolation
        const objText = await ctApi.getMeshObj(scanId, 'all_organs', 2, true);
        if (isCancelled) return;

        const loader = new OBJLoader();
        const obj = loader.parse(objText);

        if (anatomicalLayerRef.current) {
          // Dispose previous geometries and materials
          while (anatomicalLayerRef.current.children.length > 0) {
            const child = anatomicalLayerRef.current.children[0] as THREE.Mesh;
            anatomicalLayerRef.current.remove(child);
            if (child.geometry) child.geometry.dispose();
            if (Array.isArray(child.material)) {
              child.material.forEach((m) => m.dispose());
            } else if (child.material) {
              child.material.dispose();
            }
          }

          // Reset discrete organ refs
          leftLungRef.current = null;
          rightLungRef.current = null;
          heartRef.current = null;
          airwayRef.current = null;

          // Signature Clinical Workstation Solid Materials
          const leftLungMaterial = new THREE.MeshPhysicalMaterial({
            color: 0x3b82f6, // Clinical Royal Blue
            roughness: 0.36,
            metalness: 0.06,
            clearcoat: 0.16,
            clearcoatRoughness: 0.45,
            transparent: surfaceOpacity < 1.0,
            opacity: surfaceOpacity,
            wireframe: showWireframeOverlay,
            side: THREE.DoubleSide,
            depthWrite: true,
          });

          const rightLungMaterial = new THREE.MeshPhysicalMaterial({
            color: 0xf59e0b, // Clinical Vibrant Amber Orange
            roughness: 0.36,
            metalness: 0.06,
            clearcoat: 0.16,
            clearcoatRoughness: 0.45,
            transparent: surfaceOpacity < 1.0,
            opacity: surfaceOpacity,
            wireframe: showWireframeOverlay,
            side: THREE.DoubleSide,
            depthWrite: true,
          });

          const cardiacMaterial = new THREE.MeshPhysicalMaterial({
            color: 0xbe123c, // Deep crimson burgundy for heart
            roughness: 0.30,
            metalness: 0.08,
            clearcoat: 0.22,
            clearcoatRoughness: 0.35,
            transparent: surfaceOpacity < 1.0,
            opacity: surfaceOpacity,
            wireframe: showWireframeOverlay,
            side: THREE.DoubleSide,
            depthWrite: true,
          });

          const airwayMaterial = new THREE.MeshPhysicalMaterial({
            color: 0xeab308, // Gold for airway tree
            roughness: 0.34,
            metalness: 0.08,
            clearcoat: 0.14,
            clearcoatRoughness: 0.42,
            transparent: surfaceOpacity < 1.0,
            opacity: surfaceOpacity,
            wireframe: showWireframeOverlay,
            side: THREE.DoubleSide,
            depthWrite: true,
          });

          // Identify and separate discrete organ children; strictly remove any Point cloud artifacts
          obj.traverse((child) => {
            if ((child as any).isPoints || (child.name || '').toLowerCase().includes('nodule') || (child.name || '').toLowerCase().includes('annotation')) {
              child.visible = false;
              return;
            }
            if ((child as THREE.Mesh).isMesh) {
              const mesh = child as THREE.Mesh;
              const nameLower = (mesh.name || '').toLowerCase();

              if (nameLower.includes('nodule') || nameLower.includes('annotation')) {
                mesh.visible = false;
                return;
              }

              if (nameLower.includes('lung_3') || nameLower.includes('left')) {
                mesh.material = leftLungMaterial;
                leftLungRef.current = mesh;
              } else if (nameLower.includes('lung_4') || nameLower.includes('right')) {
                mesh.material = rightLungMaterial;
                rightLungRef.current = mesh;
              } else if (nameLower.includes('cardiac') || nameLower.includes('heart')) {
                mesh.material = cardiacMaterial;
                heartRef.current = mesh;
              } else if (nameLower.includes('airway') || nameLower.includes('trachea')) {
                mesh.material = airwayMaterial;
                airwayRef.current = mesh;
              } else {
                // If unnamed, check bounding box centroid in physical/Three space
                mesh.geometry.computeBoundingBox();
                const center = mesh.geometry.boundingBox?.getCenter(new THREE.Vector3());
                if (center && center.x > 0) {
                  mesh.material = leftLungMaterial;
                  if (!leftLungRef.current) leftLungRef.current = mesh;
                } else {
                  mesh.material = rightLungMaterial;
                  if (!rightLungRef.current) rightLungRef.current = mesh;
                }
              }
              mesh.geometry.computeVertexNormals();
            }
          });

          // Reset rootGroup transform before calculating bounding box
          if (rootGroupRef.current) {
            rootGroupRef.current.position.set(0, 0, 0);
            rootGroupRef.current.rotation.set(0, 0, 0);
          }

          const box = new THREE.Box3().setFromObject(obj);
          const size = box.getSize(new THREE.Vector3());
          const center = box.getCenter(new THREE.Vector3());
          const maxDim = Math.max(size.x, size.y, size.z, 80);

          // Center the anatomical geometry to local (0, 0, 0)
          obj.position.sub(center);
          meshCenterRef.current.copy(center);
          meshZRangeRef.current = {
            minZ: box.min.z - center.z,
            maxZ: box.max.z - center.z,
          };
          if (polarGridRef.current) {
            polarGridRef.current.position.set(0, 0, meshZRangeRef.current.minZ - 10);
          }

          anatomicalLayerRef.current.add(obj);
          loadedMeshRef.current = obj;
          cachedScanIdRef.current = scanId;

          // Apply initial structure visibility and vertex counting
          updateVisibilityAndCounts(structure);

          // Dynamically frame camera around anatomical volume
          if (cameraRef.current && controlsRef.current) {
            const camera = cameraRef.current;
            const controls = controlsRef.current;
            const fov = camera.fov * (Math.PI / 180);
            let cameraDist = Math.abs(maxDim / (2 * Math.tan(fov / 2))) * 1.35;
            if (!Number.isFinite(cameraDist) || cameraDist <= 0) {
              cameraDist = 450;
            }
            cameraDist = Math.max(cameraDist, 250);
            cameraDistRef.current = cameraDist;

            controls.target.set(0, 0, 0);
            controls.minDistance = 20;
            controls.maxDistance = Math.max(8000, cameraDist * 5);

            camera.near = 1;
            camera.far = Math.max(20000, cameraDist * 10);
            camera.position.set(0, -cameraDist, cameraDist * 0.45);
            camera.up.set(0, 0, 1);
            camera.updateProjectionMatrix();
            controls.update();
            updateViewLabel();
          }
        }
      } catch (err: any) {
        if (!isCancelled) {
          setError(err.message || 'Failed to stream 3D OBJ mesh from backend');
        }
      } finally {
        if (!isCancelled) {
          setIsLoading(false);
        }
      }
    };

    loadMesh();

    return () => {
      isCancelled = true;
    };
  }, [scanId]);

  // 3. Instant Structure Visibility Update when `structure` prop changes
  useEffect(() => {
    updateVisibilityAndCounts(structure);
    reframeCameraToStructure(structure);

    if (structure === 'heart' && !heartRef.current && anatomicalLayerRef.current) {
      setIsLoading(true);
      ctApi.getMeshObj(scanId, 'heart', 1, true).then((heartObj) => {
        if (!heartObj) return;
        const loader = new OBJLoader();
        const parsed = loader.parse(heartObj);
        parsed.traverse((child) => {
          if ((child as THREE.Mesh).isMesh) {
            const m = child as THREE.Mesh;
            m.material = new THREE.MeshStandardMaterial({
              color: 0xbe123c, // Deep crimson burgundy for heart
              roughness: 0.32,
              metalness: 0.08,
              transparent: surfaceOpacity < 1.0,
              opacity: surfaceOpacity,
              wireframe: showWireframeOverlay,
              side: THREE.DoubleSide,
              depthWrite: true,
            });
            m.geometry.computeVertexNormals();
            heartRef.current = m;
            m.visible = true;
            anatomicalLayerRef.current?.add(m);
            setVertexCount(m.geometry.attributes.position.count);
            reframeCameraToStructure('heart');
          }
        });
      }).catch((e) => console.warn('Could not load heart mesh dynamically:', e))
      .finally(() => setIsLoading(false));
    } else if (structure === 'airways' && !airwayRef.current && anatomicalLayerRef.current) {
      setIsLoading(true);
      ctApi.getMeshObj(scanId, 'airways', 1, true).then((airwayObj) => {
        if (!airwayObj) return;
        const loader = new OBJLoader();
        const parsed = loader.parse(airwayObj);
        parsed.traverse((child) => {
          if ((child as THREE.Mesh).isMesh) {
            const m = child as THREE.Mesh;
            m.material = new THREE.MeshStandardMaterial({
              color: 0xeab308, // Gold for airway tree
              roughness: 0.35,
              metalness: 0.08,
              transparent: surfaceOpacity < 1.0,
              opacity: surfaceOpacity,
              wireframe: showWireframeOverlay,
              side: THREE.DoubleSide,
              depthWrite: true,
            });
            m.geometry.computeVertexNormals();
            airwayRef.current = m;
            m.visible = true;
            anatomicalLayerRef.current?.add(m);
            setVertexCount(m.geometry.attributes.position.count);
            reframeCameraToStructure('airways');
          }
        });
      }).catch((e) => console.warn('Could not load airway mesh dynamically:', e))
      .finally(() => setIsLoading(false));
    }
  }, [structure, scanId, updateVisibilityAndCounts, reframeCameraToStructure, showWireframeOverlay, surfaceOpacity]);

  // 4. Update Material Shading & 3D Grad-CAM Vertex Projection
  useEffect(() => {
    if (!loadedMeshRef.current) return;

    const hasHeatmap = Boolean(show3dGradCam && gradCamHeatmap2d && gradCamHeatmap2d.length > 0);
    let globalBounds: { minX: number; maxX: number; minY: number; maxY: number; minZ: number; maxZ: number } | undefined;

    if (hasHeatmap && (leftLungRef.current || rightLungRef.current)) {
      const box = new THREE.Box3();
      if (leftLungRef.current) box.union(new THREE.Box3().setFromObject(leftLungRef.current));
      if (rightLungRef.current) box.union(new THREE.Box3().setFromObject(rightLungRef.current));
      if (!box.isEmpty()) {
        globalBounds = {
          minX: box.min.x,
          maxX: box.max.x,
          minY: box.min.y,
          maxY: box.max.y,
          minZ: box.min.z,
          maxZ: box.max.z,
        };
      }
    }

    const { minZ, maxZ } = meshZRangeRef.current;
    clipPlaneRef.current.constant = maxZ - cutawayFraction * (maxZ - minZ);

    loadedMeshRef.current.traverse((child) => {
      if ((child as THREE.Mesh).isMesh) {
        const mesh = child as THREE.Mesh;
        const isLeft = mesh === leftLungRef.current;
        const isRight = mesh === rightLungRef.current;

        if (mesh.material && !Array.isArray(mesh.material)) {
          const mat = mesh.material as THREE.MeshStandardMaterial;
          mat.wireframe = showWireframeOverlay;
          mat.opacity = surfaceOpacity;
          mat.transparent = surfaceOpacity < 1.0;
          mat.clippingPlanes = cutawayEnabled ? [clipPlaneRef.current] : [];

          if ((isLeft || isRight) && hasHeatmap && gradCamHeatmap2d) {
            applyGradCamVertexColors(mesh.geometry, gradCamHeatmap2d, {
              flipHorizontal: true,
              baseRgb: isLeft ? [0.23, 0.51, 0.96] : [0.96, 0.62, 0.04],
              globalBounds,
            });
            mat.vertexColors = true;
            mat.color.setHex(0xffffff);
          } else {
            mat.vertexColors = false;
            if (isLeft) mat.color.setHex(0x3b82f6);
            else if (isRight) mat.color.setHex(0xf59e0b);
          }
          mat.needsUpdate = true;
        }
      }
    });
  }, [
    showWireframeOverlay,
    surfaceOpacity,
    show3dGradCam,
    gradCamHeatmap2d,
    cutawayEnabled,
    cutawayFraction,
    scanId,
    isLoading,
  ]);

  // 5. Render 3D Nodule Spheres using Canonical CoordinateTransformService
  useEffect(() => {
    if (!annotationLayerRef.current) return;

    // Pulmonary nodules are parenchyma-specific; hide when isolating heart or airways
    const isParenchymal = structure !== 'heart' && structure !== 'airways' && structure !== 'cardiac';
    annotationLayerRef.current.visible = showAnnotations && isParenchymal;
    if (!showAnnotations || !isParenchymal) return;

    // Clear previous nodule spheres (keep crosshairs group)
    const toRemove: THREE.Object3D[] = [];
    annotationLayerRef.current.children.forEach((child) => {
      if (child !== crosshairGroupRef.current) {
        toRemove.push(child);
      }
    });
    toRemove.forEach((child) => {
      annotationLayerRef.current?.remove(child);
      if ((child as THREE.Mesh).geometry) (child as THREE.Mesh).geometry.dispose();
      if ((child as THREE.Mesh).material) {
        const mat = (child as THREE.Mesh).material;
        if (Array.isArray(mat)) mat.forEach((m) => m.dispose());
        else mat.dispose();
      }
    });

    // Clear crosshairs
    if (crosshairGroupRef.current) {
      while (crosshairGroupRef.current.children.length > 0) {
        const line = crosshairGroupRef.current.children[0] as THREE.Line;
        crosshairGroupRef.current.remove(line);
        if (line.geometry) line.geometry.dispose();
        if (line.material) (line.material as THREE.Material).dispose();
      }
    }

    const center = meshCenterRef.current;

    annotations.forEach((nodule) => {
      const isSelected = selectedNoduleId === nodule.nodule_id;
      // Restrained, clinically realistic nodule radius in millimeters
      const radius = Math.max((nodule.diameter_mm || 6.0) / 2.0, 2.4);

      // Transform physical LPS coordinates to Three.js centered render coordinates
      const renderPos = CoordinateTransformService.physicalToRender(
        { x: nodule.coordX_mm, y: nodule.coordY_mm, z: nodule.coordZ_mm },
        { x: center.x, y: center.y, z: center.z }
      );

      const sphereGeom = new THREE.SphereGeometry(radius, 16, 16);
      const sphereMat = new THREE.MeshStandardMaterial({
        color: isSelected ? 0xef4444 : 0xf59e0b,
        emissive: isSelected ? 0xdc2626 : 0xb45309,
        emissiveIntensity: isSelected ? 0.75 : 0.35,
        roughness: 0.25,
        metalness: 0.40,
      });

      const sphere = new THREE.Mesh(sphereGeom, sphereMat);
      sphere.position.set(renderPos.x, renderPos.y, renderPos.z);
      sphere.userData = { noduleId: nodule.nodule_id };

      annotationLayerRef.current?.add(sphere);

      // Render 3D Crosshairs if selected
      if (isSelected && crosshairGroupRef.current) {
        const crosshairLen = Math.max(radius * 2.5, 12.0);
        const crosshairMat = new THREE.LineBasicMaterial({ color: 0xef4444, linewidth: 2 });

        const addAxis = (axis: 'x' | 'y' | 'z') => {
          const pts: THREE.Vector3[] = [];
          if (axis === 'x') {
            pts.push(new THREE.Vector3(renderPos.x - crosshairLen, renderPos.y, renderPos.z));
            pts.push(new THREE.Vector3(renderPos.x + crosshairLen, renderPos.y, renderPos.z));
          } else if (axis === 'y') {
            pts.push(new THREE.Vector3(renderPos.x, renderPos.y - crosshairLen, renderPos.z));
            pts.push(new THREE.Vector3(renderPos.x, renderPos.y + crosshairLen, renderPos.z));
          } else {
            pts.push(new THREE.Vector3(renderPos.x, renderPos.y, renderPos.z - crosshairLen));
            pts.push(new THREE.Vector3(renderPos.x, renderPos.y, renderPos.z + crosshairLen));
          }
          const geo = new THREE.BufferGeometry().setFromPoints(pts);
          crosshairGroupRef.current?.add(new THREE.Line(geo, crosshairMat));
        };

        addAxis('x');
        addAxis('y');
        addAxis('z');
      }
    });
  }, [annotations, selectedNoduleId, showAnnotations, structure]);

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

  // Smoothly animate camera onto canonical orientation preset
  const setAnatomicalView = (view: AnatomicalCameraPreset) => {
    if (!cameraRef.current || !controlsRef.current) return;
    const dist = cameraDistRef.current || 450;
    const pose = computeCameraPresetPose(view, dist, new THREE.Vector3(0, 0, 0), 0.45);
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
    triggerCanvasPngSnapshot(rendererRef.current, `lungvision_ct_volumetric_${structure}_${scanId}.png`);
  };

  return (
    <div
      ref={wrapperRef}
      className="relative group w-full h-full min-h-[460px] rounded-xl overflow-hidden border border-[#e2e8f0] bg-[#090314] shadow-inner"
    >
      <div ref={mountRef} className="w-full h-full three-canvas-container" />

      {/* Empty State Overlay when requested structure has 0 vertices */}
      {vertexCount === 0 && !isLoading && (
        <div className="absolute inset-0 flex flex-col items-center justify-center p-6 text-center bg-[#090314]/90 backdrop-blur-xs z-10 pointer-events-none">
          <div className="w-12 h-12 rounded-full bg-slate-800/80 flex items-center justify-center mb-3 text-amber-400">
            <svg className="w-6 h-6" fill="none" stroke="currentColor" viewBox="0 0 24 24">
              <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={1.5} d="M12 9v2m0 4h.01m-6.938 4h13.856c1.54 0 2.502-1.667 1.732-3L13.732 4c-.77-1.333-2.694-1.333-3.464 0L3.34 16c-.77 1.333.192 3 1.732 3z" />
            </svg>
          </div>
          <h4 className="text-sm font-semibold text-white mb-1">
            {structure === 'heart'
              ? 'Heart Not Segmented in This Scan'
              : structure === 'airways'
              ? 'Airways Not Segmented in This Scan'
              : `No Surface Data for '${structure}'`}
          </h4>
          <p className="text-xs text-slate-300 max-w-sm mb-2">
            {structure === 'heart' || structure === 'airways'
              ? 'Choose Bilateral Lungs, Left Lung, or Right Lung above to inspect the active patient lung meshes.'
              : 'No surface vertices were extracted for this structure in the active CT scan.'}
          </p>
        </div>
      )}

      {/* Top Left Floating Status Card */}
      <div className="absolute top-3 left-3 flex flex-col gap-1.5 z-20">
        <div
          className="flex items-center gap-2 bg-white/90 backdrop-blur-md px-3 py-1.5 rounded-lg border border-[#e2e8f0] text-xs text-[#1a082e] shadow-md"
          title={`${vertexCount.toLocaleString()} mesh vertices rendered`}
        >
          <span className="w-2 h-2 rounded-full bg-emerald-500 animate-pulse" />
          <span className="font-semibold text-[#1a082e]">
            {structure === 'heart' ? 'Heart Anatomy' : structure === 'airways' ? 'Airway Tree' : '3D CT Lung Surface'}
          </span>
          <span className="text-[10px] font-mono text-[#74688b]">
            {(vertexCount / 1000).toFixed(1)}k pts
          </span>
        </div>
        {show3dGradCam && gradCamHeatmap2d && gradCamHeatmap2d.length > 0 && (
          <HeatmapLegendBadge diseaseLabel={gradCamDiseaseLabel} />
        )}
      </div>

      {/* Top Right Floating Toolbar */}
      <div className="absolute top-3 right-3 flex flex-col items-end gap-2 max-w-[calc(100%-1.5rem)] z-20">
        <div className="flex flex-wrap items-center justify-end gap-1.5 bg-white/92 backdrop-blur-md p-1.5 rounded-lg border border-[#e2e8f0] shadow-md">
          {gradCamHeatmap2d && gradCamHeatmap2d.length > 0 && (
            <button
              onClick={() => setShow3dGradCam((prev) => !prev)}
              className={`px-2 py-1 rounded text-[11px] font-mono transition-all flex items-center gap-1.5 ${
                show3dGradCam
                  ? 'bg-rose-600 text-white font-bold shadow-xs border border-rose-700'
                  : 'bg-slate-100 text-slate-600 hover:text-slate-900 border border-slate-200'
              }`}
              title="Show/Hide AI Attention Map projected onto the 3D lungs"
            >
              <Flame className="w-3.5 h-3.5" />
              <span>3D AI Map</span>
            </button>
          )}
          <button
            onClick={() => setShowAnnotations((prev) => !prev)}
            className={`px-2 py-1 rounded text-[11px] font-mono transition-all flex items-center gap-1.5 ${
              showAnnotations
                ? 'bg-amber-500 text-white font-bold shadow-xs border border-amber-600'
                : 'bg-slate-100 text-slate-500 hover:text-slate-800 border border-slate-200'
            }`}
            title={showAnnotations ? 'Hide pulmonary nodule markers' : 'Show pulmonary nodule markers'}
          >
            {showAnnotations ? <Eye className="w-3.5 h-3.5" /> : <EyeOff className="w-3.5 h-3.5" />}
            <span>Nodules ({annotations.length})</span>
          </button>

          <button
            onClick={() => setCutawayEnabled((prev) => !prev)}
            className={`px-2 py-1 rounded text-[11px] font-mono transition-all flex items-center gap-1.5 ${
              cutawayEnabled
                ? 'bg-cyan-600 text-white font-bold shadow-xs border border-cyan-700'
                : 'bg-slate-100 text-slate-600 hover:text-slate-900 border border-slate-200'
            }`}
            title="Toggle interactive 3D cross-section cutaway to look inside the lungs"
          >
            <Scissors className="w-3.5 h-3.5" />
            <span>Slice Cut</span>
          </button>

          <button
            onClick={() => setShowWireframeOverlay((prev) => !prev)}
            className={`px-2 py-1 rounded text-[11px] font-mono transition-all flex items-center gap-1.5 ${
              showWireframeOverlay
                ? 'bg-amber-500 text-white font-bold shadow-xs border border-amber-600'
                : 'bg-slate-100 text-slate-600 hover:text-slate-900 border border-slate-200'
            }`}
            title="Toggle mesh wireframe overlay"
          >
            <Grid className="w-3.5 h-3.5" />
            <span>Wireframe</span>
          </button>

          <button
            onClick={() => setSurfaceOpacity((prev) => (prev >= 0.95 ? 0.70 : 0.95))}
            className="px-1.5 py-1 rounded text-[10px] font-mono hover:bg-slate-100 text-[#5e4b75] hover:text-[#1a082e] border border-slate-200"
            title={`Toggle transparency (${Math.round(surfaceOpacity * 100)}% opacity)`}
          >
            {Math.round(surfaceOpacity * 100)}%
          </button>

          <div className="flex items-center gap-0.5 border-l border-[#e2e8f0] pl-1.5 text-[10px] font-mono">
            {(['AP', 'PA', 'RL', 'LL', 'SI'] as const).map((view) => (
              <button
                key={view}
                onClick={() => setAnatomicalView(view)}
                className="px-1.5 py-1 rounded hover:bg-slate-100 text-[#5e4b75] hover:text-amber-800 transition-colors"
                title={`Glide camera to ${view} orientation`}
              >
                {view}
              </button>
            ))}
          </div>

          <Button
            variant="ghost"
            size="sm"
            className={`p-1.5 h-auto transition-colors ${
              isAutoRotating ? 'text-amber-800 bg-amber-50 font-semibold' : 'text-[#5e4b75] hover:text-[#1a082e]'
            }`}
            onClick={() => setIsAutoRotating((prev) => !prev)}
            title={isAutoRotating ? 'Pause 360° Turntable' : 'Start 360° Turntable'}
          >
            {isAutoRotating ? <Pause className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5" />}
          </Button>

          <Button
            variant="ghost"
            size="sm"
            className="text-[#5e4b75] hover:text-amber-800 p-1.5 h-auto transition-colors"
            onClick={handleExportSnapshot}
            title="Save 3D Snapshot (PNG)"
          >
            <Camera className="w-3.5 h-3.5" />
          </Button>

          <Button
            variant="ghost"
            size="sm"
            className="text-[#5e4b75] hover:text-[#1a082e] p-1.5 h-auto transition-colors"
            onClick={() => setAnatomicalView('OBLIQUE')}
            title="Reset Camera View"
          >
            <RotateCcw className="w-3.5 h-3.5" />
          </Button>

          <Button
            variant="ghost"
            size="sm"
            className="text-[#5e4b75] hover:text-[#1a082e] p-1.5 h-auto transition-colors"
            onClick={handleToggleFullscreen}
            title={isFullscreen ? 'Exit Fullscreen' : 'Fullscreen 3D Viewport'}
          >
            {isFullscreen ? <Minimize2 className="w-3.5 h-3.5" /> : <Maximize2 className="w-3.5 h-3.5" />}
          </Button>
        </div>

        {/* Interactive Axial Cross-Section Cutaway Slider */}
        {cutawayEnabled && (
          <div className="bg-white/95 backdrop-blur-md px-3 py-2 rounded-lg border border-cyan-300 shadow-lg flex items-center gap-3 text-[11px] animate-panel-enter">
            <span className="font-semibold text-cyan-900 whitespace-nowrap">Cutaway Depth</span>
            <input
              type="range"
              min={0.05}
              max={0.9}
              step={0.02}
              value={cutawayFraction}
              onChange={(e) => setCutawayFraction(parseFloat(e.target.value))}
              className="w-28 accent-cyan-600 cursor-pointer"
              aria-label="Cutaway slice depth"
            />
            <span className="font-mono text-[10px] text-[#5e4b75] min-w-[34px] text-right">
              {Math.round(cutawayFraction * 100)}%
            </span>
          </div>
        )}
      </div>

      {/* Interactive Nodule Hover Tooltip with Anatomical Correspondence */}
      {hoveredNodule && (
        <div
          className="absolute z-30 pointer-events-none bg-white/95 backdrop-blur-md p-2.5 rounded-lg border border-amber-400 text-xs shadow-xl font-mono text-[#1a082e]"
          style={{
            left: `${Math.min(hoveredNodule.x + 12, 340)}px`,
            top: `${Math.min(hoveredNodule.y + 12, 300)}px`,
          }}
        >
          <div className="flex items-center gap-1.5 text-amber-800 font-bold mb-1">
            <Crosshair className="w-3.5 h-3.5" />
            <span>Nodule: {hoveredNodule.nodule.nodule_id}</span>
          </div>
          <div className="text-[11px] text-[#5e4b75] space-y-0.5">
            <div>Diameter: <span className="text-[#1a082e] font-semibold">{hoveredNodule.nodule.diameter_mm.toFixed(1)} mm</span></div>
            <div className="text-[10px] text-emerald-700 font-semibold">
              {hoveredNodule.nodule.coordX_mm > 0 ? 'Left Lung' : 'Right Lung'} · Click to inspect in MPR
            </div>
          </div>
        </div>
      )}

      {/* Loading Overlay */}
      {isLoading && (
        <div className="absolute inset-0 bg-white/90 backdrop-blur-sm flex flex-col items-center justify-center gap-3 z-30">
          <RefreshCw className="w-8 h-8 text-amber-600 animate-spin" />
          <p className="text-xs font-mono text-amber-900 font-semibold">
            Building 3D Lung Surface...
          </p>
        </div>
      )}

      {/* Error Overlay */}
      {error && (
        <div className="absolute inset-0 bg-white/95 p-6 flex flex-col items-center justify-center text-center z-30">
          <p className="text-sm font-semibold text-rose-700 mb-1">Mesh Stream Error</p>
          <p className="text-xs text-[#5e4b75] max-w-md">{error}</p>
        </div>
      )}

      {/* Bottom HUD Bar */}
      <div className="absolute bottom-3 left-3 right-3 flex items-center justify-between pointer-events-none z-20">
        <div className="text-[10px] text-[#5e4b75] font-mono bg-white/90 backdrop-blur-sm px-2.5 py-1 rounded-md border border-[#e2e8f0] shadow-xs opacity-0 group-hover:opacity-100 transition-opacity duration-200">
          Drag: Rotate · Right-Drag: Pan · Scroll: Zoom · Click sphere: Open slice
        </div>

        <div className="text-[10px] font-mono text-amber-900 bg-amber-50/90 backdrop-blur-sm px-2.5 py-1 rounded-md border border-amber-300 flex items-center gap-1.5 shadow-xs font-semibold ml-auto">
          <span className="w-1.5 h-1.5 rounded-full bg-amber-500" />
          <span>{activeViewName.toUpperCase()}</span>
        </div>
      </div>
    </div>
  );
};
