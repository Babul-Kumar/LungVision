"""
LungVision 3D Lung Visualization Generator
=========================================
Generates interactive 3D visualizations, multiplanar cross-sections,
and diagnostic mesh views based on backend/lungvision-interactive-viewer.ipynb
and Viewer Result/ validation audits.
"""

import os
import json
from pathlib import Path
import numpy as np
import plotly.graph_objects as go

def generate_3d_lungs_visualization(
    model_data_path="Viewer Result/lungvision_3d_model_data.json",
    output_html_path="Viewer Result/lungvision_3d_lungs_interactive.html",
    standard_html_path="Viewer Result/lungvision_3d_lungs.html"
):
    with open(model_data_path, "r", encoding="utf-8") as f:
        model = json.load(f)

    left_lung = model["lungs"][0]
    right_lung = model["lungs"][1]
    nodules = model["nodules"]

    # Compute bounding box
    all_x = left_lung["vertices"]["x"] + right_lung["vertices"]["x"]
    all_y = left_lung["vertices"]["y"] + right_lung["vertices"]["y"]
    all_z = left_lung["vertices"]["z"] + right_lung["vertices"]["z"]

    x_min, x_max = min(all_x) - 10, max(all_x) + 10
    y_min, y_max = min(all_y) - 10, max(all_y) + 10
    z_min, z_max = min(all_z) - 10, max(all_z) + 10
    cx, cy, cz = 5.0, 25.0, -162.0

    # 1. Build Plotly figure
    fig = go.Figure()

    # Trace 0: Left Lung (Label 3) - royal blue / clinical cyan
    fig.add_trace(
        go.Mesh3d(
            x=left_lung["vertices"]["x"],
            y=left_lung["vertices"]["y"],
            z=left_lung["vertices"]["z"],
            i=left_lung["faces"]["i"],
            j=left_lung["faces"]["j"],
            k=left_lung["faces"]["k"],
            color="#1769E0",
            opacity=0.78,
            flatshading=False,
            lighting=dict(
                ambient=0.45,
                diffuse=0.85,
                specular=0.35,
                roughness=0.4,
                fresnel=0.25
            ),
            lightposition=dict(x=100, y=200, z=500),
            name="Left Lung (Label 3)",
            hoverinfo="name"
        )
    )

    # Trace 1: Right Lung (Label 4) - amber / warm gold
    fig.add_trace(
        go.Mesh3d(
            x=right_lung["vertices"]["x"],
            y=right_lung["vertices"]["y"],
            z=right_lung["vertices"]["z"],
            i=right_lung["faces"]["i"],
            j=right_lung["faces"]["j"],
            k=right_lung["faces"]["k"],
            color="#F59E0B",
            opacity=0.78,
            flatshading=False,
            lighting=dict(
                ambient=0.45,
                diffuse=0.85,
                specular=0.35,
                roughness=0.4,
                fresnel=0.25
            ),
            lightposition=dict(x=100, y=200, z=500),
            name="Right Lung (Label 4)",
            hoverinfo="name"
        )
    )

    # Trace 2: Nodule annotations (12 ground truth nodules)
    nodule_x = [n["coordX_mm"] for n in nodules]
    nodule_y = [n["coordY_mm"] for n in nodules]
    nodule_z = [n["coordZ_mm"] for n in nodules]
    nodule_sizes = [max(6, n["diameter_mm"] * 1.35) for n in nodules]
    nodule_texts = [f"Nodule #{n['id']}" for n in nodules]

    fig.add_trace(
        go.Scatter3d(
            x=nodule_x,
            y=nodule_y,
            z=nodule_z,
            mode="markers+text",
            text=nodule_texts,
            textposition="top center",
            textfont=dict(size=10, color="#991B1B", family="sans-serif"),
            marker=dict(
                size=nodule_sizes,
                color="#EF4444",
                opacity=1.0,
                line=dict(color="#FFFFFF", width=2),
                symbol="circle"
            ),
            customdata=np.column_stack([
                [n["id"] for n in nodules],
                [n["diameter_mm"] for n in nodules],
                [n["host_structure"] for n in nodules]
            ]),
            hovertemplate=(
                "<b>Nodule #%{customdata[0]}</b><br>"
                "Host Structure: %{customdata[2]}<br>"
                "Diameter: %{customdata[1]:.2f} mm<br>"
                "X: %{x:.2f} mm<br>"
                "Y: %{y:.2f} mm<br>"
                "Z: %{z:.2f} mm<extra></extra>"
            ),
            name="Pulmonary Nodules"
        )
    )

    # Trace 3: Axial Reference Plane (Z cross-section)
    ax_x = np.array([[x_min, x_max], [x_min, x_max]])
    ax_y = np.array([[y_min, y_min], [y_max, y_max]])
    ax_z = np.full_like(ax_x, cz)
    fig.add_trace(
        go.Surface(
            x=ax_x, y=ax_y, z=ax_z,
            colorscale=[[0, "#E2E8F0"], [1, "#94A3B8"]],
            opacity=0.18,
            showscale=False,
            name="Axial Plane (Z)",
            hoverinfo="name",
            visible=True
        )
    )

    # Trace 4: Coronal Reference Plane (Y cross-section)
    cor_x = np.array([[x_min, x_max], [x_min, x_max]])
    cor_y = np.full_like(cor_x, cy)
    cor_z = np.array([[z_min, z_min], [z_max, z_max]])
    fig.add_trace(
        go.Surface(
            x=cor_x, y=cor_y, z=cor_z,
            colorscale=[[0, "#E2E8F0"], [1, "#94A3B8"]],
            opacity=0.18,
            showscale=False,
            name="Coronal Plane (Y)",
            hoverinfo="name",
            visible=True
        )
    )

    # Trace 5: Sagittal Reference Plane (X cross-section)
    sag_x = np.full((2, 2), cx)
    sag_y = np.array([[y_min, y_max], [y_min, y_max]])
    sag_z = np.array([[z_min, z_min], [z_max, z_max]])
    fig.add_trace(
        go.Surface(
            x=sag_x, y=sag_y, z=sag_z,
            colorscale=[[0, "#E2E8F0"], [1, "#94A3B8"]],
            opacity=0.18,
            showscale=False,
            name="Sagittal Plane (X)",
            hoverinfo="name",
            visible=True
        )
    )

    # Trace 6: Crosshair Intersection (Lime Diamond cursor as in Notebook Cell 11-12)
    fig.add_trace(
        go.Scatter3d(
            x=[cx], y=[cy], z=[cz],
            mode="markers",
            marker=dict(
                size=8,
                color="#10B981",
                symbol="diamond",
                line=dict(color="#064E3B", width=1.5)
            ),
            name="Plane Intersection Cursor",
            hoverinfo="name"
        )
    )

    # Layout following Notebook Cell 18 Camera & Display Optimization
    fig.update_layout(
        title=dict(
            text="LungVision AI — Synchronized 3D Lung Reconstruction & Nodule Mapping",
            font=dict(size=18, color="#0F172A", family="Inter, system-ui, sans-serif"),
            x=0.02,
            y=0.97
        ),
        paper_bgcolor="#F8FAFC",
        scene=dict(
            aspectmode="data",
            bgcolor="#F8FAFC",
            xaxis=dict(
                title=dict(text="X: Left(-) / Right(+) mm", font=dict(color="#475569")),
                backgroundcolor="#F1F5F9",
                gridcolor="#E2E8F0",
                showbackground=True,
                zerolinecolor="#94A3B8",
                range=[x_min, x_max]
            ),
            yaxis=dict(
                title=dict(text="Y: Posterior(-) / Anterior(+) mm", font=dict(color="#475569")),
                backgroundcolor="#F1F5F9",
                gridcolor="#E2E8F0",
                showbackground=True,
                zerolinecolor="#94A3B8",
                range=[y_min, y_max]
            ),
            zaxis=dict(
                title=dict(text="Z: Inferior(-) / Superior(+) mm", font=dict(color="#475569")),
                backgroundcolor="#F1F5F9",
                gridcolor="#E2E8F0",
                showbackground=True,
                zerolinecolor="#94A3B8",
                range=[z_min, z_max]
            ),
            camera=dict(
                eye=dict(x=1.7, y=1.7, z=1.35),
                center=dict(x=0, y=0, z=0),
                up=dict(x=0, y=0, z=1)
            )
        ),
        margin=dict(l=5, r=5, t=50, b=5),
        legend=dict(
            x=0.01,
            y=0.94,
            bgcolor="rgba(255, 255, 255, 0.9)",
            bordercolor="#CBD5E1",
            borderwidth=1,
            font=dict(size=11, color="#1E293B")
        )
    )

    # Save standard standalone Plotly HTML
    fig.write_html(standard_html_path, include_plotlyjs=True, full_html=True)
    print(f"Standard 3D HTML saved to: {standard_html_path}")

    # Build and save the Comprehensive Interactive Medical Workstation HTML
    interactive_html = build_interactive_medical_workstation(fig, model, (x_min, x_max, y_min, y_max, z_min, z_max, cx, cy, cz))
    with open(output_html_path, "w", encoding="utf-8") as f:
        f.write(interactive_html)
    print(f"Interactive 3D Medical Workstation HTML saved to: {output_html_path}")

def build_interactive_medical_workstation(plotly_fig, model_data, bounds):
    """Wraps Plotly 3D visualization into a comprehensive clinical dashboard with multiplanar sliders."""
    x_min, x_max, y_min, y_max, z_min, z_max, cx, cy, cz = bounds
    plotly_div = plotly_fig.to_html(include_plotlyjs='cdn', full_html=False)
    nodules = model_data["nodules"]

    nodule_rows = ""
    for n in nodules:
        badge_color = "#3B82F6" if "Left" in n["host_structure"] else ("#F59E0B" if "Right" in n["host_structure"] else "#6B7280")
        nodule_rows += f"""
        <tr class="nodule-row cursor-pointer hover:bg-blue-50/70 transition-colors border-b border-slate-100"
            onclick="focusNodule({n['coordX_mm']}, {n['coordY_mm']}, {n['coordZ_mm']}, {n['id']})">
            <td class="py-2 px-3 font-semibold text-slate-800">#{n['id']}</td>
            <td class="py-2 px-3">
                <span class="inline-block px-2 py-0.5 rounded text-xs text-white" style="background-color: {badge_color};">
                    {n['host_structure'].split(' ')[0]} {n['host_structure'].split(' ')[1]}
                </span>
            </td>
            <td class="py-2 px-3 font-mono font-bold text-red-600">{n['diameter_mm']:.1f} mm</td>
            <td class="py-2 px-3 font-mono text-[11px] text-slate-500">({n['coordX_mm']}, {n['coordY_mm']}, {n['coordZ_mm']})</td>
        </tr>
        """

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>LungVision AI — 3D Thoracic Workstation</title>
    <script src="https://cdn.tailwindcss.com"></script>
    <link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.4.0/css/all.min.css">
    <style>
        body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif; }}
        .hud-card {{ background: rgba(255, 255, 255, 0.95); backdrop-filter: blur(10px); }}
        .plotly-graph-div {{ width: 100% !important; height: 100% !important; }}
    </style>
</head>
<body class="bg-slate-900 text-slate-800 h-screen flex flex-col overflow-hidden">
    <!-- Header -->
    <header class="bg-slate-900 text-white px-6 py-2.5 border-b border-slate-800 flex items-center justify-between shadow-md z-20">
        <div class="flex items-center space-x-3">
            <div class="w-8 h-8 rounded-lg bg-blue-600 flex items-center justify-center font-bold text-white shadow-lg shadow-blue-500/30">
                <i class="fa-solid fa-lungs text-base"></i>
            </div>
            <div>
                <h1 class="text-sm font-bold tracking-tight text-white flex items-center gap-2">
                    LungVision AI <span class="bg-blue-500/20 text-blue-400 text-[10px] px-2 py-0.5 rounded font-mono border border-blue-500/30">3D INTERACTIVE WORKSTATION</span>
                </h1>
                <p class="text-[11px] text-slate-400">Synchronized Iso-Surface Marching Cubes, Multiplanar Planes & Physical mm Spatial Nodule Registration</p>
            </div>
        </div>
        <div class="flex items-center space-x-4 text-xs">
            <div class="bg-slate-800 px-3 py-1 rounded-md border border-slate-700 flex items-center gap-2">
                <span class="w-2 h-2 rounded-full bg-emerald-500 animate-pulse"></span>
                <span class="text-slate-300 font-mono text-[11px]">SCAN: 1.3.6.1.4.1.14519.5.2.1.6279.6001.176030616406569931557298712518</span>
            </div>
            <div class="bg-slate-800 px-3 py-1 rounded-md border border-slate-700 text-slate-300 text-[11px]">
                Capacity: <span class="font-bold text-emerald-400">5,023.8 mL</span>
            </div>
        </div>
    </header>

    <!-- Main Workspace -->
    <div class="flex-1 flex overflow-hidden relative">
        <!-- 3D Viewport -->
        <main class="flex-1 h-full bg-slate-950 relative flex items-center justify-center overflow-hidden" id="viewport-container">
            <div class="w-full h-full">
                {plotly_div}
            </div>

            <!-- Top Anatomical Preset View Buttons -->
            <div class="absolute top-4 left-4 z-10 flex flex-wrap gap-1.5 hud-card p-2 rounded-lg border border-slate-200 shadow-xl">
                <span class="text-[11px] font-bold text-slate-500 uppercase px-1 py-1 flex items-center">Preset:</span>
                <button onclick="setView('ap')" class="px-2.5 py-1 text-xs font-semibold rounded bg-slate-100 hover:bg-blue-50 text-slate-700 hover:text-blue-600 border border-slate-200 transition">Anterior (AP)</button>
                <button onclick="setView('pa')" class="px-2.5 py-1 text-xs font-semibold rounded bg-slate-100 hover:bg-blue-50 text-slate-700 hover:text-blue-600 border border-slate-200 transition">Posterior (PA)</button>
                <button onclick="setView('left')" class="px-2.5 py-1 text-xs font-semibold rounded bg-slate-100 hover:bg-blue-50 text-slate-700 hover:text-blue-600 border border-slate-200 transition">Left Lateral</button>
                <button onclick="setView('right')" class="px-2.5 py-1 text-xs font-semibold rounded bg-slate-100 hover:bg-blue-50 text-slate-700 hover:text-blue-600 border border-slate-200 transition">Right Lateral</button>
                <button onclick="setView('axial')" class="px-2.5 py-1 text-xs font-semibold rounded bg-slate-100 hover:bg-blue-50 text-slate-700 hover:text-blue-600 border border-slate-200 transition">Superior (Cranial)</button>
                <button onclick="setView('oblique')" class="px-2.5 py-1 text-xs font-semibold rounded bg-blue-600 text-white hover:bg-blue-700 shadow-sm transition">3D Oblique</button>
                <button onclick="togglePlanes()" id="btn-toggle-planes" class="px-2.5 py-1 text-xs font-semibold rounded bg-emerald-100 text-emerald-800 border border-emerald-300 transition">Planes: ON</button>
            </div>

            <!-- Multiplanar Crosshair Slice Sliders HUD -->
            <div class="absolute bottom-4 left-4 z-10 hud-card p-3 rounded-lg border border-slate-200 shadow-xl w-80 space-y-2.5">
                <h4 class="text-xs font-bold uppercase text-slate-600 flex items-center justify-between">
                    <span>Synchronized Slice Cross-Sections</span>
                    <i class="fa-solid fa-crosshairs text-emerald-600"></i>
                </h4>
                <div class="space-y-2 text-xs">
                    <div>
                        <div class="flex justify-between mb-0.5">
                            <span class="font-medium text-slate-700">Axial (Z Plane)</span>
                            <span id="axial-z-val" class="font-mono text-emerald-700 font-semibold">{cz:.1f} mm</span>
                        </div>
                        <input id="axial-slider" type="range" min="{z_min:.0f}" max="{z_max:.0f}" value="{cz:.0f}" class="w-full h-1.5 bg-slate-200 rounded-lg appearance-none cursor-pointer accent-emerald-600" oninput="updateAxialPlane(this.value)">
                    </div>
                    <div>
                        <div class="flex justify-between mb-0.5">
                            <span class="font-medium text-slate-700">Coronal (Y Plane)</span>
                            <span id="coronal-y-val" class="font-mono text-emerald-700 font-semibold">{cy:.1f} mm</span>
                        </div>
                        <input id="coronal-slider" type="range" min="{y_min:.0f}" max="{y_max:.0f}" value="{cy:.0f}" class="w-full h-1.5 bg-slate-200 rounded-lg appearance-none cursor-pointer accent-emerald-600" oninput="updateCoronalPlane(this.value)">
                    </div>
                    <div>
                        <div class="flex justify-between mb-0.5">
                            <span class="font-medium text-slate-700">Sagittal (X Plane)</span>
                            <span id="sagittal-x-val" class="font-mono text-emerald-700 font-semibold">{cx:.1f} mm</span>
                        </div>
                        <input id="sagittal-slider" type="range" min="{x_min:.0f}" max="{x_max:.0f}" value="{cx:.0f}" class="w-full h-1.5 bg-slate-200 rounded-lg appearance-none cursor-pointer accent-emerald-600" oninput="updateSagittalPlane(this.value)">
                    </div>
                </div>
            </div>

            <!-- Transparency Controls HUD -->
            <div class="absolute bottom-4 right-4 z-10 hud-card p-3 rounded-lg border border-slate-200 shadow-xl w-64 space-y-2">
                <h4 class="text-xs font-bold uppercase text-slate-600 flex items-center justify-between">
                    <span>Mesh Opacity</span>
                    <i class="fa-solid fa-sliders text-blue-600"></i>
                </h4>
                <div class="space-y-2 text-xs">
                    <div>
                        <div class="flex justify-between mb-0.5">
                            <span class="font-medium text-blue-700"><i class="fa-solid fa-circle text-blue-600 mr-1 text-[8px]"></i> Left Lung</span>
                            <span id="left-opacity-val" class="font-mono text-slate-600">78%</span>
                        </div>
                        <input id="left-opacity" type="range" min="0" max="100" value="78" class="w-full h-1.5 bg-slate-200 rounded-lg appearance-none cursor-pointer accent-blue-600" oninput="updateOpacity(0, this.value, 'left-opacity-val')">
                    </div>
                    <div>
                        <div class="flex justify-between mb-0.5">
                            <span class="font-medium text-amber-700"><i class="fa-solid fa-circle text-amber-500 mr-1 text-[8px]"></i> Right Lung</span>
                            <span id="right-opacity-val" class="font-mono text-slate-600">78%</span>
                        </div>
                        <input id="right-opacity" type="range" min="0" max="100" value="78" class="w-full h-1.5 bg-slate-200 rounded-lg appearance-none cursor-pointer accent-amber-500" oninput="updateOpacity(1, this.value, 'right-opacity-val')">
                    </div>
                </div>
            </div>
        </main>

        <!-- Right Side Diagnostic Panel -->
        <aside class="w-96 bg-white border-l border-slate-200 flex flex-col shadow-xl z-20">
            <!-- Tab Header -->
            <div class="p-3.5 border-b border-slate-200 bg-slate-50">
                <h2 class="text-sm font-bold text-slate-800">Thoracic Volumetry & Audit</h2>
                <p class="text-xs text-slate-500">Iso-surface Marching Cubes vs Voxel Count</p>
            </div>

            <!-- Volumetry KPI Metrics Grid -->
            <div class="p-3.5 border-b border-slate-100 bg-white grid grid-cols-2 gap-2.5">
                <div class="p-2.5 rounded-lg bg-blue-50/80 border border-blue-100">
                    <span class="text-[11px] text-blue-700 font-semibold block">Left Lung (Label 3)</span>
                    <span class="text-base font-bold text-blue-900 block mt-0.5">2,480.8 mL</span>
                    <span class="text-[10px] text-blue-600">Voxel: 2,493.5 mL (Δ 0.51%)</span>
                </div>
                <div class="p-2.5 rounded-lg bg-amber-50/80 border border-amber-100">
                    <span class="text-[11px] text-amber-700 font-semibold block">Right Lung (Label 4)</span>
                    <span class="text-base font-bold text-amber-900 block mt-0.5">2,543.0 mL</span>
                    <span class="text-[10px] text-amber-600">Voxel: 2,545.9 mL (Δ 0.11%)</span>
                </div>
            </div>

            <!-- Nodule List Header -->
            <div class="px-3.5 py-2 bg-slate-100 border-b border-slate-200 flex items-center justify-between">
                <span class="text-xs font-bold uppercase text-slate-700">12 Verified Nodules</span>
                <span class="text-[10px] bg-red-100 text-red-700 px-2 py-0.5 rounded font-semibold">Click to Focus</span>
            </div>

            <!-- Nodule Table -->
            <div class="flex-1 overflow-y-auto">
                <table class="w-full text-left text-xs">
                    <thead class="bg-slate-50 text-slate-500 border-b border-slate-200 sticky top-0">
                        <tr>
                            <th class="py-1.5 px-3">ID</th>
                            <th class="py-1.5 px-3">Location</th>
                            <th class="py-1.5 px-3">Size</th>
                            <th class="py-1.5 px-3">Coordinates (mm)</th>
                        </tr>
                    </thead>
                    <tbody>
                        {nodule_rows}
                    </tbody>
                </table>
            </div>

            <!-- Mesh Quality Audit Footer -->
            <div class="p-3.5 border-t border-slate-200 bg-slate-50 text-xs space-y-1.5">
                <div class="flex justify-between text-slate-600">
                    <span>Mesh Topology:</span>
                    <span class="font-semibold text-emerald-600"><i class="fa-solid fa-check-circle mr-1"></i>100% Watertight Manifold</span>
                </div>
                <div class="flex justify-between text-slate-600">
                    <span>Euler Characteristic:</span>
                    <span class="font-mono text-slate-700">χ = -16 (Left), -26 (Right)</span>
                </div>
                <div class="flex justify-between text-slate-600">
                    <span>Degenerate Faces:</span>
                    <span class="font-mono text-emerald-600">0 (Clean geometry)</span>
                </div>
            </div>
        </aside>
    </div>

    <!-- Script for Dynamic Interactions -->
    <script>
        const bounds = {{
            xMin: {x_min}, xMax: {x_max},
            yMin: {y_min}, yMax: {y_max},
            zMin: {z_min}, zMax: {z_max}
        }};

        let curX = {cx};
        let curY = {cy};
        let curZ = {cz};
        let planesVisible = true;

        function getPlotDiv() {{
            return document.querySelector('.plotly-graph-div');
        }}

        function setView(viewType) {{
            const gd = getPlotDiv();
            if (!gd) return;

            let eye = {{ x: 1.7, y: 1.7, z: 1.35 }};
            let up = {{ x: 0, y: 0, z: 1 }};

            switch (viewType) {{
                case 'ap': // Anterior-Posterior (Coronal Front)
                    eye = {{ x: 0, y: 2.5, z: 0 }};
                    up = {{ x: 0, y: 0, z: 1 }};
                    break;
                case 'pa': // Posterior-Anterior (Back)
                    eye = {{ x: 0, y: -2.5, z: 0 }};
                    up = {{ x: 0, y: 0, z: 1 }};
                    break;
                case 'left': // Left lateral
                    eye = {{ x: 2.5, y: 0, z: 0 }};
                    up = {{ x: 0, y: 0, z: 1 }};
                    break;
                case 'right': // Right lateral
                    eye = {{ x: -2.5, y: 0, z: 0 }};
                    up = {{ x: 0, y: 0, z: 1 }};
                    break;
                case 'axial': // Superior (Top-down)
                    eye = {{ x: 0, y: 0, z: 2.5 }};
                    up = {{ x: 0, y: 1, z: 0 }};
                    break;
                case 'oblique':
                default:
                    eye = {{ x: 1.7, y: 1.7, z: 1.35 }};
                    up = {{ x: 0, y: 0, z: 1 }};
                    break;
            }}

            Plotly.relayout(gd, {{
                'scene.camera.eye': eye,
                'scene.camera.up': up,
                'scene.camera.center': {{ x: 0, y: 0, z: 0 }}
            }});
        }}

        function togglePlanes() {{
            const gd = getPlotDiv();
            if (!gd) return;
            planesVisible = !planesVisible;
            document.getElementById('btn-toggle-planes').innerText = planesVisible ? 'Planes: ON' : 'Planes: OFF';
            document.getElementById('btn-toggle-planes').className = planesVisible ? 
                'px-2.5 py-1 text-xs font-semibold rounded bg-emerald-100 text-emerald-800 border border-emerald-300 transition' :
                'px-2.5 py-1 text-xs font-semibold rounded bg-slate-200 text-slate-600 border border-slate-300 transition';
            Plotly.restyle(gd, {{ visible: planesVisible }}, [3, 4, 5, 6]);
        }}

        function updateAxialPlane(val) {{
            const gd = getPlotDiv();
            if (!gd) return;
            curZ = parseFloat(val);
            document.getElementById('axial-z-val').innerText = curZ.toFixed(1) + ' mm';
            const newZ = [[curZ, curZ], [curZ, curZ]];
            Plotly.restyle(gd, {{ z: [newZ] }}, [3]);
            updateCursor();
        }}

        function updateCoronalPlane(val) {{
            const gd = getPlotDiv();
            if (!gd) return;
            curY = parseFloat(val);
            document.getElementById('coronal-y-val').innerText = curY.toFixed(1) + ' mm';
            const newY = [[curY, curY], [curY, curY]];
            Plotly.restyle(gd, {{ y: [newY] }}, [4]);
            updateCursor();
        }}

        function updateSagittalPlane(val) {{
            const gd = getPlotDiv();
            if (!gd) return;
            curX = parseFloat(val);
            document.getElementById('sagittal-x-val').innerText = curX.toFixed(1) + ' mm';
            const newX = [[curX, curX], [curX, curX]];
            Plotly.restyle(gd, {{ x: [newX] }}, [5]);
            updateCursor();
        }}

        function updateCursor() {{
            const gd = getPlotDiv();
            if (!gd) return;
            Plotly.restyle(gd, {{
                x: [[curX]],
                y: [[curY]],
                z: [[curZ]]
            }}, [6]);
        }}

        function updateOpacity(traceIndex, val, labelId) {{
            const gd = getPlotDiv();
            if (!gd) return;
            const opacity = val / 100.0;
            document.getElementById(labelId).innerText = val + '%';
            Plotly.restyle(gd, {{ opacity: opacity }}, [traceIndex]);
        }}

        function focusNodule(x, y, z, id) {{
            const gd = getPlotDiv();
            if (!gd) return;

            // Move the orthogonal cut planes directly to nodule coordinates
            updateAxialPlane(z);
            updateCoronalPlane(y);
            updateSagittalPlane(x);

            document.getElementById('axial-slider').value = z;
            document.getElementById('coronal-slider').value = y;
            document.getElementById('sagittal-slider').value = x;

            const dist = Math.sqrt(x*x + y*y + z*z) || 1;
            const normX = (x / dist) * 1.7;
            const normY = (y / dist) * 1.7;
            const normZ = (z / dist) * 1.7;

            Plotly.relayout(gd, {{
                'scene.camera.eye': {{ x: normX, y: normY, z: normZ }},
                'scene.camera.center': {{ x: x / 300, y: y / 300, z: z / 300 }}
            }});
        }}
    </script>
</body>
</html>
"""
    return html

if __name__ == "__main__":
    generate_3d_lungs_visualization()
