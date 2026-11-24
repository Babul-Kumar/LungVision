import React, { useEffect, useRef, useState, useCallback } from 'react';
import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { OBJLoader } from 'three/examples/jsm/loaders/OBJLoader.js';
import { CTAnnotationItem } from '@/types/ct';
import { ctApi } from '@/services/api/ctApi';
import { CoordinateTransformService } from '@/services/coordinates/CoordinateTransformService';
import { RefreshCw, RotateCcw, Camera, Play, Pause, Crosshair, Grid, Eye, EyeOff } from 'lucide-react';
import { Button } from '@/components/common/Button';

interface ThreeMeshCanvasProps {
  scanId: string;
  structure: string;
  annotations: CTAnnotationItem[];
  selectedNoduleId?: string | null;
  onSelectNodule?: (noduleId: string) => void;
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
}) => {
  const mountRef = useRef<HTMLDivElement>(null);
  const [isLoading, setIsLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [vertexCount, setVertexCount] = useState(0);
  const [isAutoRotating, setIsAutoRotating] = useState(false);
  const [activeViewName, setActiveViewName] = useState<string>('Oblique 3D');
  const [hoveredNodule, setHoveredNodule] = useState<HoveredNoduleInfo | null>(null);

  // Visualization & Layer States
  const [showWireframeOverlay, setShowWireframeOverlay] = useState<boolean>(false);
  const [surfaceOpacity, setSurfaceOpacity] = useState<number>(0.95);
  const [showAnnotations, setShowAnnotations] = useState<boolean>(true);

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
    const pos = cameraRef.current.position;
    const x = Math.abs(pos.x);
    const y = Math.abs(pos.y);
    const z = Math.abs(pos.z);

    let newLabel = 'Anterior Oblique 3D';
    if (z > x * 2 && z > y * 2) {
      newLabel = pos.z > 0 ? 'Superior (Axial Top)' : 'Inferior (Axial Bottom)';
    } else if (y > x * 1.5 && y > z * 1.5) {
      newLabel = pos.y < 0 ? 'Anterior (Frontal AP)' : 'Posterior (Dorsal PA)';
    } else if (x > y * 1.5 && x > z * 1.5) {
      newLabel = pos.x > 0 ? 'Right Lateral' : 'Left Lateral';
    }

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

    controls.target.copy(center);
    controls.minDistance = 10;
    controls.maxDistance = Math.max(6000, targetDist * 5);

    camera.near = 1;
    camera.far = Math.max(12000, targetDist * 10);
    camera.position.set(center.x, center.y - targetDist, center.z + targetDist * 0.42);
    camera.up.set(0, 0, 1);
    camera.updateProjectionMatrix();
    controls.update();
    updateViewLabel();
  }, [updateViewLabel]);

  // 1. Initialize Scene, Camera, Renderer, Controls
  useEffect(() => {
    const container = mountRef.current;
    if (!container) return;

    const width = Math.max(container.clientWidth || 600, 300);
    const height = Math.max(container.clientHeight || 450, 300);

    // Scene with Deep Clinical Imaging Canvas (#090314)
    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x090314);
    sceneRef.current = scene;

    // Camera with broad clinical view bounds
    const camera = new THREE.PerspectiveCamera(45, width / height, 1, 25000);
    camera.position.set(0, -550, 220); // Standard anterior-oblique clinical view
    camera.up.set(0, 0, 1); // Z-axis pointing up (anatomical craniocaudal)
    cameraRef.current = camera;

    // Renderer with high-DPI and preserveDrawingBuffer for snapshots
    const renderer = new THREE.WebGLRenderer({
      antialias: true,
      alpha: true,
      preserveDrawingBuffer: true,
    });
    renderer.setSize(width, height);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.20;
    rendererRef.current = renderer;

    container.appendChild(renderer.domElement);

    // Controls
    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.05;
    controls.maxDistance = 15000;
    controls.minDistance = 20;
    controls.target.set(0, 0, 0);
    controls.addEventListener('change', updateViewLabel);
    controlsRef.current = controls;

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
    const animate = () => {
      animFrameIdRef.current = requestAnimationFrame(animate);
      if (isAutoRotatingRef.current && rootGroupRef.current) {
        rootGroupRef.current.rotation.z += 0.006;
      }
      controls.update();
      renderer.render(scene, camera);
    };
    animate();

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
      controls.dispose();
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
          const leftLungMaterial = new THREE.MeshStandardMaterial({
            color: 0x3b82f6, // Clinical Royal Blue
            roughness: 0.38,
            metalness: 0.08,
            transparent: surfaceOpacity < 1.0,
            opacity: surfaceOpacity,
            wireframe: showWireframeOverlay,
            side: THREE.DoubleSide,
            depthWrite: true,
          });

          const rightLungMaterial = new THREE.MeshStandardMaterial({
            color: 0xf59e0b, // Clinical Vibrant Amber Orange
            roughness: 0.38,
            metalness: 0.08,
            transparent: surfaceOpacity < 1.0,
            opacity: surfaceOpacity,
            wireframe: showWireframeOverlay,
            side: THREE.DoubleSide,
            depthWrite: true,
          });

          const cardiacMaterial = new THREE.MeshStandardMaterial({
            color: 0xbe123c, // Deep crimson burgundy for heart
            roughness: 0.32,
            metalness: 0.08,
            transparent: surfaceOpacity < 1.0,
            opacity: surfaceOpacity,
            wireframe: showWireframeOverlay,
            side: THREE.DoubleSide,
            depthWrite: true,
          });

          const airwayMaterial = new THREE.MeshStandardMaterial({
            color: 0xeab308, // Gold for airway tree
            roughness: 0.35,
            metalness: 0.08,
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

  // 4. Update Material Shading when Wireframe Overlay or Opacity changes
  useEffect(() => {
    if (!loadedMeshRef.current) return;
    loadedMeshRef.current.traverse((child) => {
      if ((child as THREE.Mesh).isMesh) {
        const mesh = child as THREE.Mesh;
        if (mesh.material && !Array.isArray(mesh.material)) {
          const mat = mesh.material as THREE.MeshStandardMaterial;
          mat.wireframe = showWireframeOverlay;
          mat.opacity = surfaceOpacity;
          mat.transparent = surfaceOpacity < 1.0;
          mat.needsUpdate = true;
        }
      }
    });
  }, [showWireframeOverlay, surfaceOpacity]);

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

  // View angle preset dispatcher
  const setAnatomicalView = (view: 'AP' | 'PA' | 'RL' | 'LL' | 'SI' | 'OBLIQUE') => {
    if (!cameraRef.current || !controlsRef.current) return;
    const camera = cameraRef.current;
    const controls = controlsRef.current;

    controls.target.set(0, 0, 0);
    const dist = cameraDistRef.current || 450;

    switch (view) {
      case 'AP':
        camera.position.set(0, -dist, 0);
        camera.up.set(0, 0, 1);
        break;
      case 'PA':
        camera.position.set(0, dist, 0);
        camera.up.set(0, 0, 1);
        break;
      case 'RL':
        camera.position.set(dist, 0, 0);
        camera.up.set(0, 0, 1);
        break;
      case 'LL':
        camera.position.set(-dist, 0, 0);
        camera.up.set(0, 0, 1);
        break;
      case 'SI':
        camera.position.set(0, 0, dist);
        camera.up.set(0, 1, 0);
        break;
      case 'OBLIQUE':
      default:
        camera.position.set(0, -dist, dist * 0.45);
        camera.up.set(0, 0, 1);
        break;
    }

    controls.update();
    updateViewLabel();
  };

  const handleExportSnapshot = () => {
    if (!rendererRef.current) return;
    const dataUrl = rendererRef.current.domElement.toDataURL('image/png');
    const link = document.createElement('a');
    link.download = `lungvision_ct_volumetric_${structure}_${scanId}.png`;
    link.href = dataUrl;
    link.click();
  };

  return (
    <div className="relative w-full h-full min-h-[460px] rounded-xl overflow-hidden border border-[#e2e8f0] bg-[#090314] shadow-inner">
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
              ? 'Cardiac Contour (Label 2) Absent in this Volume'
              : structure === 'airways'
              ? 'Airway Tree (Label 5) Absent in this Volume'
              : `Structure '${structure}' Has No Surface Data`}
          </h4>
          <p className="text-xs text-slate-300 max-w-sm mb-2">
            {structure === 'heart'
              ? 'The cardiac contour is outside this thoracic subvolume. Please select Bilateral Lungs, Left Lung, or Right Lung to view active solid CT meshes.'
              : structure === 'airways'
              ? 'Trachea and bronchial tree are not segmented for this scan. Please select Bilateral Lungs, Left Lung, or Right Lung to view active solid CT meshes.'
              : 'No mesh vertices were extracted for this structure in the active CT volume.'}
          </p>
        </div>
      )}

      {/* Top Left Floating Status Card - Clinical Workstation Telemetry */}
      <div className="absolute top-3 left-3 flex items-center gap-2 bg-white/95 backdrop-blur-md px-3 py-1.5 rounded-lg border border-[#e2e8f0] text-xs font-mono text-[#1a082e] shadow-md z-20">
        <span className="w-2 h-2 rounded-full bg-emerald-500 animate-pulse" />
        <span className="font-semibold text-[#1a082e]">
          {structure === 'heart' ? 'Cardiac Anatomy Mesh' : structure === 'airways' ? 'Airway Tree Mesh' : 'CT Volumetric Mesh'}
        </span>
        <span className="text-slate-300">|</span>
        <span className="text-[#5e4b75]">{vertexCount.toLocaleString()} Vertices</span>
      </div>

      {/* Top Right Floating Toolbar: Camera Presets, Layer Toggles, Wireframe Overlay & Actions */}
      <div className="absolute top-3 right-3 flex items-center gap-1.5 bg-white/95 backdrop-blur-md p-1.5 rounded-lg border border-[#e2e8f0] shadow-md z-20">
        {/* Annotation Layer Toggle */}
        <button
          onClick={() => setShowAnnotations((prev) => !prev)}
          className={`px-2 py-1 rounded text-[11px] font-mono transition-all flex items-center gap-1.5 ${
            showAnnotations
              ? 'bg-amber-500 text-white font-bold shadow-xs border border-amber-600'
              : 'bg-slate-100 text-slate-500 hover:text-slate-800 border border-slate-200'
          }`}
          title={showAnnotations ? 'Hide Nodule Annotations Layer' : 'Show Nodule Annotations Layer'}
        >
          {showAnnotations ? <Eye className="w-3.5 h-3.5" /> : <EyeOff className="w-3.5 h-3.5" />}
          <span>Nodules ({annotations.length})</span>
        </button>

        {/* Optional Wireframe Inspection Overlay Toggle (Default False) */}
        <button
          onClick={() => setShowWireframeOverlay((prev) => !prev)}
          className={`px-2 py-1 rounded text-[11px] font-mono transition-all flex items-center gap-1.5 ${
            showWireframeOverlay
              ? 'bg-amber-500 text-white font-bold shadow-xs border border-amber-600'
              : 'bg-slate-100 text-slate-600 hover:text-slate-900 border border-slate-200'
          }`}
          title="Toggle Optional Wireframe Inspection Overlay"
        >
          <Grid className="w-3.5 h-3.5" />
          <span>Wireframe</span>
        </button>

        {/* Opacity Control Button */}
        <button
          onClick={() => setSurfaceOpacity((prev) => (prev >= 0.95 ? 0.70 : 0.95))}
          className="px-1.5 py-1 rounded text-[10px] font-mono hover:bg-slate-100 text-[#5e4b75] hover:text-[#1a082e] border border-slate-200"
          title={`Toggle Solid Surface Opacity (${Math.round(surfaceOpacity * 100)}%)`}
        >
          {Math.round(surfaceOpacity * 100)}%
        </button>

        <div className="flex items-center gap-1 border-l border-[#e2e8f0] pl-1.5 text-[10px] font-mono">
          {(['AP', 'PA', 'RL', 'LL', 'SI'] as const).map((view) => (
            <button
              key={view}
              onClick={() => setAnatomicalView(view)}
              className="px-1.5 py-1 rounded hover:bg-slate-100 text-[#5e4b75] hover:text-amber-800 transition-colors"
              title={`${view} View`}
            >
              {view}
            </button>
          ))}
        </div>

        {/* Auto-Turntable Toggle */}
        <Button
          variant="ghost"
          size="sm"
          className={`p-1.5 h-auto transition-colors ${
            isAutoRotating ? 'text-amber-800 bg-amber-50 font-semibold' : 'text-[#5e4b75] hover:text-[#1a082e]'
          }`}
          onClick={() => setIsAutoRotating((prev) => !prev)}
          title={isAutoRotating ? 'Pause 360° Rotation' : 'Start 360° Rotation'}
        >
          {isAutoRotating ? <Pause className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5" />}
        </Button>

        {/* Export Snapshot */}
        <Button
          variant="ghost"
          size="sm"
          className="text-[#5e4b75] hover:text-amber-800 p-1.5 h-auto transition-colors"
          onClick={handleExportSnapshot}
          title="Export High-Res Snapshot (PNG)"
        >
          <Camera className="w-3.5 h-3.5" />
        </Button>

        {/* Reset Camera to Oblique 3/4 */}
        <Button
          variant="ghost"
          size="sm"
          className="text-[#5e4b75] hover:text-[#1a082e] p-1.5 h-auto transition-colors"
          onClick={() => setAnatomicalView('OBLIQUE')}
          title="Reset Camera View"
        >
          <RotateCcw className="w-3.5 h-3.5" />
        </Button>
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
            <div>Physical: ({hoveredNodule.nodule.coordX_mm.toFixed(1)}, {hoveredNodule.nodule.coordY_mm.toFixed(1)}, {hoveredNodule.nodule.coordZ_mm.toFixed(1)}) mm</div>
            <div>Diameter: <span className="text-[#1a082e] font-semibold">{hoveredNodule.nodule.diameter_mm.toFixed(1)} mm</span></div>
            <div className="text-[10px] text-emerald-700 font-semibold">
              Host: {hoveredNodule.nodule.coordX_mm > 0 ? 'Left Lung Parenchyma' : 'Right Lung Parenchyma'}
            </div>
          </div>
        </div>
      )}

      {/* Loading Overlay */}
      {isLoading && (
        <div className="absolute inset-0 bg-white/90 backdrop-blur-sm flex flex-col items-center justify-center gap-3 z-30">
          <RefreshCw className="w-8 h-8 text-amber-600 animate-spin" />
          <p className="text-xs font-mono text-amber-900 font-semibold">
            Streaming Watertight Marching Cubes Mesh...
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

      {/* Bottom HUD Bar: Active View Pill & Mouse Controls */}
      <div className="absolute bottom-3 left-3 right-3 flex items-center justify-between pointer-events-none z-20">
        <div className="text-[10px] text-[#5e4b75] font-mono bg-white/90 backdrop-blur-sm px-2.5 py-1 rounded-md border border-[#e2e8f0] shadow-xs">
          Left Click: Rotate · Right Click: Pan · Scroll: Zoom
        </div>

        <div className="text-[10px] font-mono text-amber-900 bg-amber-50/95 backdrop-blur-sm px-2.5 py-1 rounded-md border border-amber-300 flex items-center gap-1.5 shadow-xs font-semibold">
          <span className="w-1.5 h-1.5 rounded-full bg-amber-500 animate-pulse" />
          <span>VIEW: {activeViewName.toUpperCase()}</span>
        </div>
      </div>
    </div>
  );
};
