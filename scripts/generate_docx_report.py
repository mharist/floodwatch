"""Generate a professional Microsoft Word (.docx) final report for FloodWatch."""

from __future__ import annotations

from pathlib import Path
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import qn, nsdecls


NAVY = RGBColor(0x0F, 0x17, 0x2A)
BLUE = RGBColor(0x1D, 0x4E, 0xD8)
SLATE = RGBColor(0x33, 0x41, 0x55)
MUTED = RGBColor(0x64, 0x74, 0x8B)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
HEX_NAVY = "0F172A"
HEX_ALT = "F1F5F9"
HEX_BORDER = "CBD5E1"


def set_cell_shading(cell, color_hex: str) -> None:
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{color_hex}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def set_table_borders(table, color_hex: str = HEX_BORDER) -> None:
    tbl_pr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'<w:top w:val="single" w:sz="4" w:space="0" w:color="{color_hex}"/>'
        f'<w:bottom w:val="single" w:sz="6" w:space="0" w:color="{HEX_NAVY}"/>'
        f'<w:insideH w:val="single" w:sz="4" w:space="0" w:color="{color_hex}"/>'
        f'<w:left w:val="none"/><w:right w:val="none"/><w:insideV w:val="none"/>'
        f'</w:tblBorders>'
    )
    tbl_pr.append(borders)


def add_styled_table(doc: Document, headers: list[str], rows: list[list[str]], col_widths=None) -> None:
    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_table_borders(table)

    # Header row
    hdr_cells = table.rows[0].cells
    for i, text in enumerate(headers):
        cell = hdr_cells[i]
        set_cell_shading(cell, HEX_NAVY)
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        p = cell.paragraphs[0]
        p.paragraph_format.space_before = Pt(4)
        p.paragraph_format.space_after = Pt(4)
        run = p.add_run(text)
        run.bold = True
        run.font.size = Pt(9.5)
        run.font.color.rgb = WHITE

    # Data rows
    for r_idx, row_data in enumerate(rows):
        row_cells = table.rows[r_idx + 1].cells
        for c_idx, val in enumerate(row_data):
            cell = row_cells[c_idx]
            if r_idx % 2 == 1:
                set_cell_shading(cell, HEX_ALT)
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            p = cell.paragraphs[0]
            p.paragraph_format.space_before = Pt(3)
            p.paragraph_format.space_after = Pt(3)
            run = p.add_run(str(val))
            run.font.size = Pt(9)
            run.font.color.rgb = SLATE

    if col_widths:
        for row in table.rows:
            for i, w in enumerate(col_widths):
                row.cells[i].width = Inches(w)

    doc.add_paragraph()


def add_heading(doc: Document, text: str, level: int = 1) -> None:
    p = doc.add_heading(text, level=level)
    run = p.runs[0]
    run.font.color.rgb = NAVY if level == 1 else BLUE
    run.font.size = Pt(15 if level == 1 else 12)
    run.bold = True
    p.paragraph_format.space_before = Pt(14 if level == 1 else 10)
    p.paragraph_format.space_after = Pt(4)
    if level == 1:
        pPr = p._p.get_or_add_pPr()
        pBdr = parse_xml(
            f'<w:pBdr {nsdecls("w")}>'
            f'<w:bottom w:val="single" w:sz="6" w:space="2" w:color="1D4ED8"/>'
            f'</w:pBdr>'
        )
        pPr.append(pBdr)


def add_body(doc: Document, text: str, bold_prefix: str | None = None) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(5)
    p.paragraph_format.line_spacing = 1.15
    if bold_prefix:
        rb = p.add_run(bold_prefix)
        rb.bold = True
        rb.font.size = Pt(10)
        rb.font.color.rgb = NAVY
    r = p.add_run(text)
    r.font.size = Pt(10)
    r.font.color.rgb = SLATE


def add_bullet(doc: Document, title: str, text: str) -> None:
    p = doc.add_paragraph(style="List Bullet")
    p.paragraph_format.space_after = Pt(2.5)
    r1 = p.add_run(f"{title}: ")
    r1.bold = True
    r1.font.size = Pt(9.5)
    r1.font.color.rgb = NAVY
    r2 = p.add_run(text)
    r2.font.size = Pt(9.5)
    r2.font.color.rgb = SLATE


def add_page_number_footer(section) -> None:
    footer = section.footer
    p = footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("FloodWatch — Final Technical Report  |  Page ")
    r.font.size = Pt(8.5)
    r.font.color.rgb = MUTED
    fld = parse_xml(r'<w:fldSimple %s w:instr="PAGE"/>' % nsdecls("w"))
    p._p.append(fld)


def build_report(out_path: Path) -> None:
    doc = Document()

    # Margins & base font
    for section in doc.sections:
        section.top_margin = Inches(0.75)
        section.bottom_margin = Inches(0.75)
        section.left_margin = Inches(0.8)
        section.right_margin = Inches(0.8)
        section.different_first_page_header_footer = True
        add_page_number_footer(section)

    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(10)
    normal.font.color.rgb = SLATE

    # === COVER PAGE ===
    for _ in range(5):
        doc.add_paragraph()

    t = doc.add_paragraph()
    t.alignment = WD_ALIGN_PARAGRAPH.CENTER
    rt = t.add_run("FLOODWATCH")
    rt.font.size = Pt(38)
    rt.bold = True
    rt.font.color.rgb = NAVY

    sub = doc.add_paragraph()
    sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    rs = sub.add_run("High-Performance 2D Shallow Water Equations\nRiver-Basin Flood Forecasting Platform")
    rs.font.size = Pt(16)
    rs.font.color.rgb = BLUE

    doc.add_paragraph()
    tag = doc.add_paragraph()
    tag.alignment = WD_ALIGN_PARAGRAPH.CENTER
    rtg = tag.add_run("Final Engineering, Architecture, Verification & Benchmark Report")
    rtg.font.size = Pt(12)
    rtg.italic = True
    rtg.font.color.rgb = MUTED

    for _ in range(6):
        doc.add_paragraph()

    add_styled_table(
        doc,
        ["Project Field", "Details"],
        [
            ["Project Name", "FloodWatch — 2D SWE Flood Forecasting & Early Warning"],
            ["Author", "Muhammad Haris Tanwir (mharist)"],
            ["Repository", "https://github.com/mharist/floodwatch"],
            ["Core Stack", "C++17, OpenMP 4.5, MPI (MS-MPI / Open MPI), CUDA 13.0, FastAPI, Leaflet"],
            ["Reference Grid", "1000 × 1000 cells @ 90 m resolution (90 × 90 km basin)"],
            ["Forecast Horizon", "6 hours simulated time (21,600 s), wall-clock target ≤ 300 s"],
            ["Best Verified Runtime", "16.55 s (CUDA float32, Tesla T4) — 119.4× faster than laptop serial"],
            ["Date", "December 2026"],
        ],
        col_widths=[2.1, 4.7],
    )

    doc.add_page_break()

    # === 1. EXECUTIVE SUMMARY ===
    add_heading(doc, "1. Executive Summary")
    add_body(
        doc,
        "FloodWatch is a full-stack high-performance computing (HPC) system designed to deliver a 6-hour river-basin "
        "flood forecast in under 5 minutes (300 s wall-clock) on a reference 1000 × 1000 grid at 90 m resolution. "
        "The system ingests SRTM terrain elevation (GeoTIFF) and station rainfall records (CSV), solves the 2D "
        "depth-averaged Shallow Water Equations (SWE) using a finite-volume Rusanov scheme with well-balanced "
        "hydrostatic reconstruction, classifies villages by flood risk, and serves interactive results through a "
        "FastAPI backend and Leaflet web interface."
    )
    add_body(
        doc,
        "The computational hot path is implemented in C++17 with six runtime-selectable backends: serial, OpenMP, "
        "MPI, hybrid MPI+OpenMP, CUDA, and MPI+CUDA. CMake uses optional feature detection so the project compiles "
        "gracefully on CPU-only laptops as well as GPU clusters. Verification was performed locally on a Windows "
        "laptop (Intel Celeron N4020, MS-MPI 2.0) and on Google Colab (NVIDIA Tesla T4 GPU, CUDA 13.0, GCC 13.3.0, "
        "OpenMP 4.5, Open MPI 3.1). On the Tesla T4 GPU, the 6-hour 1000 × 1000 forecast completes in 61.71 s in "
        "double precision (float64) and 16.55 s in single precision (float32), comfortably meeting the 300 s budget."
    )

    add_styled_table(
        doc,
        ["Metric", "Target", "Verified Result", "Status"],
        [
            ["6-h forecast wall time (1000×1000)", "≤ 300 s", "61.71 s (CUDA f64) / 16.55 s (CUDA f32)", "PASS"],
            ["Lake at rest over bumpy bed", "max |v| < 1e-10", "1.767e-14 (Linux) / 1.818e-14 (Windows)", "PASS"],
            ["1D dam-break vs Stoker analytical", "L1 error < 5%", "1.04%", "PASS"],
            ["Closed-bowl mass conservation", "rel. err < 0.1%", "1.0652e-13", "PASS"],
            ["Cross-backend equivalence", "diff < 1e-9", "Bitwise identical (CPU/MPI/OMP); 0.0 (CUDA)", "PASS"],
            ["CUDA memory safety", "0 errors", "compute-sanitizer memcheck: 0 errors", "PASS"],
            ["CPU memory / UB safety", "0 errors", "ASan/UBSan CTest: 3/3 passed", "PASS"],
        ],
        col_widths=[2.4, 1.3, 2.3, 0.8],
    )

    # === 2. REQUIREMENTS TRACEABILITY ===
    add_heading(doc, "2. Requirements & Traceability")
    add_styled_table(
        doc,
        ["ID", "Requirement", "Implementation", "Status"],
        [
            ["R-A", "Read & interpolate rainfall (IDW + linear time, gap handling)", "preprocess/rainfall.py, solver/src/rainfall_interp.cpp", "Met"],
            ["R-B", "Village risk (depth, hazard h·|v|, arrival time; 0.1/0.5/1.0/2.0 m)", "solver/src/risk.cpp, postprocess/village_risk.py", "Met"],
            ["R-C", "2D Cartesian domain decomposition (MPI_Cart_create)", "solver/src/mpi_decomp.cpp", "Met"],
            ["R-D", "Halo exchange every step with MPI_PROC_NULL & corners", "solver/src/mpi_decomp.cpp (Isend/Irecv)", "Met"],
            ["R-E", "Global stable dt via MPI_Allreduce(MIN) every step", "solver/src/mpi_decomp.cpp:global_min_dt", "Met"],
            ["R-F", "2D SWE FVM, Rusanov, hydrostatic, wet/dry, friction, rain", "solver/include/swe_kernels.hpp", "Met"],
            ["R-G", "6 backends: serial, OpenMP, MPI, hybrid, CUDA, MPI+CUDA", "solver/src/*.cpp, cuda_kernels.cu, cuda_halo.cu", "Met (1-GPU tested)"],
            ["R-H", "Runtime --backend flag; graceful CMake feature detection", "CMakeLists.txt, solver/src/main.cpp", "Met"],
            ["R-I", "Integrated FastAPI backend & Leaflet web UI", "backend/api.py, jobs.py, frontend/*", "Met"],
            ["R-J", "Performance evidence: baseline, scaling, timers, 300 s gate", "bench/*, solver/include/timers.hpp, Section 8", "Met"],
        ],
        col_widths=[0.5, 2.7, 2.5, 1.1],
    )

    # === 3. ARCHITECTURE & PIPELINE ===
    add_heading(doc, "3. System Architecture & End-to-End Pipeline")
    add_body(
        doc,
        "FloodWatch decouples the HPC numerical kernel from orchestration and visualization. FastAPI manages a "
        "single-worker queued job runner so concurrent requests never oversubscribe hardware, while the C++17 "
        "solver executes the time-stepping loop and writes compact binary snapshots strictly from rank 0."
    )
    add_bullet(doc, "Stage 1 — Preprocessing (Python)", "terrain.py fills -32768 SRTM voids using Euclidean distance transform nearest-neighbour interpolation, computes the UTM EPSG code from the bounds centroid, reprojects via rasterio, and writes dem.bin + dem_meta.json. rainfall.py validates CSV schema, clips negative rainfall, and linearly interpolates missing/NaN gaps. synth_data.py provides a deterministic Gaussian-hill valley with a meandering river channel.")
    add_bullet(doc, "Stage 2 — Decomposition & Setup (C++17 / MPI)", "MpiDecomp partitions the global (ny × nx) grid using MPI_Dims_create and MPI_Cart_create into balanced rectangular subdomains with a 1-cell ghost halo (stride = local_nx + 2). Each rank precomputes normalized IDW rainfall weights for its own subdomain only.")
    add_bullet(doc, "Stage 3 — Time Loop & Overlap", "Every step computes local max wave speed, reduces global dt via MPI_Allreduce(MIN), posts non-blocking MPI_Isend/Irecv (or CUDA stream_halo pack/transfer), computes interior cells [2..ny-1, 2..nx-1] in parallel with communication, waits for halos, updates boundary strips, swaps double buffers, and updates dmax, hzmax, and arrival_min.")
    add_bullet(doc, "Stage 4 — Checkpointing & Rank-0 I/O", "Hourly depth snapshots (depth_hNN.bin) and final max_depth.bin / arrival.bin are gathered to rank 0. Periodic per-rank checkpoints (ckpt_rankN.bin) enable --resume restart after failures. meta.json records all parameters, phase timers, step counts, and the FNV-1a dmax_hash for reproducibility.")
    add_bullet(doc, "Stage 5 — Postprocessing & Web UI", "png_render.py renders transparent RGBA overlays (depth ramp & arrival-time ramp) and writes bounds.json. village_risk.py exports villages.geojson and villages.csv. The Leaflet UI polls /api/forecasts/{id} and displays interactive overlays, sortable village risk table, click-to-zoom markers, phase timers, and benchmark metrics.")

    # === 4. DATASETS & FORMATS ===
    add_heading(doc, "4. Datasets & Data Formats")
    add_styled_table(
        doc,
        ["File", "Format / Schema", "Role"],
        [
            ["dem.tif", "GeoTIFF (EPSG:4326, nodata=-32768)", "Raw SRTM elevation input (verified with rasterio: 89×105 → EPSG:32643)"],
            ["dem.bin / dem_meta.json", "float32 raw binary + JSON metadata", "Uniform metric grid (nx, ny, dx, origin, WGS84 bounds, CRS, seed)"],
            ["rainfall.csv", "station,x,y,time_min,mm_per_h", "Time-series rainfall gauges; supports NaN gap interpolation"],
            ["villages.csv", "name,lon,lat,population,row,col", "10 basin villages (channel, terrace, and highland locations)"],
            ["inflow.csv", "time_min,discharge_m3s", "Optional upstream river inflow hydrograph"],
            ["config.yaml", "YAML", "Central configuration for CFL, Manning n, horizon, thresholds, paths"],
        ],
        col_widths=[1.7, 2.2, 2.9],
    )

    # === 5. PHYSICS & NUMERICAL METHODS ===
    add_heading(doc, "5. Mathematical Model & Numerical Methods")
    add_bullet(doc, "2D Shallow Water Equations", "Depth-averaged conservation of mass (h) and momenta (hu, hv) over bed elevation z(x,y) with gravity g = 9.81 m/s², rainfall rate R (m/s), and Manning roughness n.")
    add_bullet(doc, "Finite Volume Method (FVM)", "Cell-centred explicit Euler updates U_new = U − (dt/dx)·((F_E − F_W) + (F_N − F_S)) + dt·S. Shared face fluxes guarantee exact discrete mass conservation.")
    add_bullet(doc, "Rusanov (Local Lax–Friedrichs) Flux", "At each face, F = 0.5·(F_L + F_R) − 0.5·a·(U_R* − U_L*), where wave speed a = max(|u_L| + √(g·h_L*), |u_R| + √(g·h_R*)). Simple, positivity-preserving, and ideal for a 300 s budget.")
    add_bullet(doc, "Well-Balanced Hydrostatic Reconstruction", "Audusse et al. shared face bed z_f = max(z_L, z_R), clipped depths h* = max(0, h + z − z_f), and pressure corrections 0.5·g·(h² − h*²) cancel bed-slope forces at rest and handle wet/dry fronts cleanly.")
    add_bullet(doc, "Wetting/Drying & Semi-Implicit Friction", "Cells below eps_dry = 1e-4 m have zero velocity and clamped h ≥ 0. Manning friction divides momentum by 1 + dt·g·n²·|u| / h^(4/3) to prevent instability in shallow water.")
    add_bullet(doc, "CFL Time Step", "dt = min(30 s, 0.4 · dx / max(|u| + √(g·h))), recomputed every step and synchronized across MPI ranks via MPI_Allreduce(MPI_MIN).")
    add_bullet(doc, "Rainfall IDW & Village Risk", "Spatial IDW uses weights w_k = (d² + 1)^(−p/2) with exact station-cell reproduction and linear temporal interpolation (mm/h ÷ 3.6e6 → m/s). Village risk inspects a 3×3 cell neighbourhood for peak depth, hazard h·|v|, and earliest arrival time (h > 0.1 m).")

    # === 6. HPC PARALLELISM ===
    add_heading(doc, "6. HPC Parallelism & Memory Architecture")
    add_body(
        doc,
        "The 5-point stencil is memory-bandwidth bound (~150 FLOPs per cell vs ~80 bytes transferred in double precision). "
        "FloodWatch uses a Struct-of-Arrays (SoA) layout with row-major ordering, 1-cell ghost halos, and double-buffered "
        "state swaps (swap_buffers) to maximize cache locality and coalesced GPU memory accesses."
    )
    add_styled_table(
        doc,
        ["Backend", "Parallel Mechanism", "Key Implementation Detail"],
        [
            ["serial", "Single-threaded CPU", "Deterministic correctness baseline (solver/src/serial.cpp)"],
            ["openmp", "CPU shared memory", "#pragma omp parallel for collapse(2) + reduction(max:vmax)"],
            ["mpi", "Distributed CPU", "MPI_Cart_create 2D split, non-blocking Isend/Irecv overlapped with interior compute"],
            ["hybrid", "MPI + OpenMP", "MPI_THREAD_FUNNELED: 2D subdomains + intra-rank OpenMP threads"],
            ["cuda", "Single GPU (sm_75)", "16×16 blocks, 18×18 __shared__ memory tiles, tree reduction, dual streams"],
            ["mpicuda", "Multi-GPU (MPI + CUDA)", "GPU halo pack/unpack kernels; CUDA-aware MPI or host-staged cudaMemcpyAsync"],
        ],
        col_widths=[1.0, 1.9, 3.9],
    )

    # === 7. VERIFICATION & AUDIT ===
    add_heading(doc, "7. Verification, Testing & Security Audit")
    add_bullet(doc, "CTest Suite (3/3 Passed)", "Windows (0.64–1.58 s) and Colab Linux (0.35–0.64 s): lake_at_rest = 1.767e-14 (< 1e-10), dam_break_stoker L1 = 1.04% (< 5%), mass_conservation = 1.0652e-13 (< 1e-3), rainfall IDW exactness, risk threshold edges (0.1/0.5/1.0/2.0 m + hazard upgrade), serial_vs_openmp = 0.000e+00, scatter_gather_linear_field = 0.000e+00.")
    add_bullet(doc, "Pytest Suite (5/5 Passed)", "Synthetic data & NaN cleaning, PNG/GeoJSON/CSV export, serial vs MPI (2 & 4 ranks), prime-grid 61×73 MPI (3 & 5 ranks — added after mutation testing caught an off-by-one split gap), and FastAPI end-to-end execution.")
    add_bullet(doc, "Mutation Testing", "Injected bugs one at a time in an isolated copy: removing hydrostatic correction (caught), skipping east-west halo (caught), removing MPI_Allreduce (caught via deadlock), CFL 0.4 → 1.5 (caught), dropping rain source (caught), and off-by-one split (initially escaped, then fixed by adding prime-grid test).")
    add_bullet(doc, "Sanitizers & GeoTIFF (Colab)", "compute-sanitizer --tool memcheck reported 0 errors on CUDA. ASan/UBSan debug build passed 3/3 CTest in 2.17 s. rasterio preprocessing of a void-filled GeoTIFF succeeded (89×105, EPSG:32643).")
    add_bullet(doc, "API Security & Hardening", "Whitelisted ForecastCreateBody.backend using Literal[...], bounded ranks/threads (422 on ranks=10000), verified path traversal on /files returns 404, guarded split_1d with #if FW_HAS_MPI (zero warnings), and added optional -march=native / CMAKE_CUDA_ARCHITECTURES=native.")

    # === 8. PERFORMANCE BENCHMARKS ===
    add_heading(doc, "8. Performance & Scaling Benchmarks (1000 × 1000, 6-Hour Horizon)")
    add_body(
        doc,
        "All 1000 × 1000 double-precision runs executed 6,669 time steps and produced the identical deterministic hash "
        "dmax_hash = 4c39a3f340f2cc13. On the 100 × 100 cross-backend equivalence suite (61 steps), serial, openmp, "
        "mpi, and hybrid all produced bc0c8c6d147f67fa, and CUDA vs serial had max |dmax| diff = 0.0."
    )
    add_styled_table(
        doc,
        ["Backend / Precision", "Hardware", "Compute (s)", "Halo (s)", "Reduce (s)", "Total (s)", "Speedup", "300 s Gate"],
        [
            ["serial (float64)", "Celeron N4020 (2c)", "1856.08", "0.00", "103.72", "1976.41", "1.00×", "OVER"],
            ["mpi 2 ranks (float64)", "Celeron N4020 (2c)", "988.92", "15.65", "70.24", "1082.65", "1.83×", "OVER"],
            ["mpi 4 ranks (float64)", "Celeron N4020 (2c)", "971.77", "229.97", "252.44", "1460.37", "1.35×", "OVER"],
            ["mpi 8 ranks (float64)", "Celeron N4020 (2c)", "643.48", "439.98", "727.88", "1815.95", "1.09×", "OVER"],
            ["cuda (float64)", "Colab Tesla T4", "47.27", "0.09", "3.54", "61.71", "32.0×", "PASS"],
            ["cuda (float32)", "Colab Tesla T4", "5.19", "0.08", "0.83", "16.55", "119.4×", "PASS"],
        ],
        col_widths=[1.45, 1.35, 0.85, 0.65, 0.75, 0.75, 0.65, 0.65],
    )

    chart_path = Path("bench/scaling_chart.png")
    if chart_path.exists():
        p_img = doc.add_paragraph()
        p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_img.add_run().add_picture(str(chart_path), width=Inches(6.2))
        cap = doc.add_paragraph()
        cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        rc = cap.add_run("Figure 1: Strong scaling speedup and runtime vs. 300 s budget (laptop CPU/MPI baseline).")
        rc.font.size = Pt(8.5)
        rc.italic = True
        rc.font.color.rgb = MUTED

    add_body(
        doc,
        "On the laptop CPU, 2 MPI ranks achieved 1.83× speedup (91.3% efficiency) before saturating dual-channel "
        "memory bandwidth and oversubscribing 2 physical cores at 4–8 ranks. On the Tesla T4 GPU (sm_75), high "
        "memory bandwidth and shared-memory tiling reduced total runtime to 61.71 s (float64) and 16.55 s (float32)—"
        "a 3.73× precision speedup driven by higher FP32 throughput and halved memory traffic.",
        bold_prefix="Bottleneck Analysis: ",
    )

    # === 9. LIMITATIONS & FUTURE WORK ===
    add_heading(doc, "9. Limitations & Future Work")
    add_bullet(doc, "First-Order Numerical Scheme", "Rusanov with explicit Euler is diffusive at sharp flood fronts; upgrading to second-order MUSCL-Hancock reconstruction with minmod limiting will improve wave-front sharpness.")
    add_bullet(doc, "SRTM Vertical Error & Bathymetry", "SRTM elevation carries ±5–10 m vertical error and lacks underwater river-channel bathymetry; operational deployment should burn hydrographic river networks into the DEM and calibrate Manning's n.")
    add_bullet(doc, "Open-Basin Mass Balance", "meta.json mass_error_rel currently tracks rain + inflow vs. retained volume without subtracting open-boundary outflow flux.")
    add_bullet(doc, "CUDA Inflow Kernel", "cuda_step_overlap accepts inflow_m3s / inflow_cells parameters but does not yet launch a dedicated GPU inflow kernel.")
    add_bullet(doc, "Unverified Deployment Targets", "Multi-GPU mpicuda (requires 2+ GPUs) and docker-compose up (Docker not installed locally) remain to be executed on a multi-GPU Linux cluster.")

    # === 10. CONCLUSION ===
    add_heading(doc, "10. Conclusion")
    add_body(
        doc,
        "FloodWatch demonstrates a complete, verified, end-to-end HPC flood forecasting system combining rigorous "
        "finite-volume shallow-water physics, six runtime-selectable parallel backends, automated validation "
        "(including sanitizers and mutation testing), and an interactive web UI. On a single NVIDIA Tesla T4 GPU, "
        "a full 6-hour forecast on a 1000 × 1000 basin completes in 16.55 s (float32) or 61.71 s (float64)—"
        "delivering actionable flood-risk maps well inside the 5-minute operational window."
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(out_path)
    print(f"Generated {out_path}")


if __name__ == "__main__":
    build_report(Path("docs/FloodWatch_Final_Report.docx"))
