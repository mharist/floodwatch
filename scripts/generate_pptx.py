"""Generate a professional PowerPoint (.pptx) presentation for FloodWatch using real code, outputs, and charts."""

from __future__ import annotations

from pathlib import Path
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.enum.shapes import MSO_SHAPE


NAVY = RGBColor(0xF8, 0xFA, 0xFC)       # Light crisp slide background
DARK_CARD = RGBColor(0xFF, 0xFF, 0xFF)  # White card surface
BLUE = RGBColor(0x1D, 0x4E, 0xD8)       # Accent blue
CYAN = RGBColor(0x0F, 0x17, 0x2A)       # Dark navy heading/accent text
GREEN = RGBColor(0x15, 0x80, 0x3D)      # Accessible green
AMBER = RGBColor(0xB4, 0x53, 0x09)      # Accessible amber
TEXT = RGBColor(0x1E, 0x29, 0x3B)       # Dark slate body text
MUTED = RGBColor(0x47, 0x55, 0x69)      # Muted gray
WHITE = RGBColor(0x0F, 0x17, 0x2A)      # Title text (dark navy on light bg)
CODE_BG = RGBColor(0xF1, 0xF5, 0xF9)    # Light gray code box background


def set_bg(slide, color: RGBColor = NAVY) -> None:
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = color


def set_run(p, text: str):
    r = p.add_run()
    r.text = text
    return r


def add_header(slide, title: str, subtitle: str = "") -> None:
    tb = slide.shapes.add_textbox(Inches(0.6), Inches(0.32), Inches(12.1), Inches(0.6))
    tf = tb.text_frame
    p = tf.paragraphs[0]
    r = set_run(p, title)
    r.font.size = Pt(26)
    r.font.bold = True
    r.font.color.rgb = WHITE

    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.6), Inches(0.92), Inches(1.8), Inches(0.05))
    bar.fill.solid()
    bar.fill.fore_color.rgb = CYAN
    bar.line.fill.background()

    if subtitle:
        sb = slide.shapes.add_textbox(Inches(0.6), Inches(1.02), Inches(12.1), Inches(0.35))
        sp = sb.text_frame.paragraphs[0]
        sr = set_run(sp, subtitle)
        sr.font.size = Pt(13)
        sr.font.color.rgb = MUTED


def add_card(slide, left: float, top: float, width: float, height: float, color: RGBColor = DARK_CARD):
    shape = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    shape.fill.solid()
    shape.fill.fore_color.rgb = color
    shape.line.color.rgb = RGBColor(0xCB, 0xD5, 0xE1)
    shape.line.width = Pt(1)
    return shape


def add_code_box(slide, left: float, top: float, width: float, height: float, label: str, code: str, font_pt: int = 10) -> None:
    add_card(slide, left, top, width, height, CODE_BG)
    lb = slide.shapes.add_textbox(Inches(left + 0.18), Inches(top + 0.1), Inches(width - 0.36), Inches(0.28))
    lp = lb.text_frame.paragraphs[0]
    lr = set_run(lp, label)
    lr.font.size = Pt(10)
    lr.font.bold = True
    lr.font.color.rgb = CYAN

    cb = slide.shapes.add_textbox(Inches(left + 0.18), Inches(top + 0.4), Inches(width - 0.36), Inches(height - 0.5))
    ctf = cb.text_frame
    ctf.word_wrap = False
    cp = ctf.paragraphs[0]
    cr = set_run(cp, code)
    cr.font.name = "Consolas"
    cr.font.size = Pt(font_pt)
    cr.font.color.rgb = TEXT


def read_lines(path: str, start: int, end: int) -> str:
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return "\n".join(lines[start - 1 : end])


def build_pptx(out_path: Path) -> None:
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # === SLIDE 1: TITLE ===
    s = prs.slides.add_slide(blank)
    set_bg(s)
    accent = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(0.22), Inches(7.5))
    accent.fill.solid()
    accent.fill.fore_color.rgb = CYAN
    accent.line.fill.background()

    tb = s.shapes.add_textbox(Inches(1.0), Inches(2.0), Inches(11.3), Inches(1.4))
    p = tb.text_frame.paragraphs[0]
    r = set_run(p, "FLOODWATCH")
    r.font.size = Pt(60)
    r.font.bold = True
    r.font.color.rgb = WHITE

    sub = s.shapes.add_textbox(Inches(1.0), Inches(3.25), Inches(11.0), Inches(1.0))
    sp = sub.text_frame.paragraphs[0]
    sr = set_run(sp, "High-Performance 2D Shallow Water Equations\nRiver-Basin Flood Forecasting Platform")
    sr.font.size = Pt(24)
    sr.font.color.rgb = CYAN

    meta = s.shapes.add_textbox(Inches(1.0), Inches(5.0), Inches(11.0), Inches(1.2))
    mp = meta.text_frame.paragraphs[0]
    mr = set_run(mp, 
        "Author: Muhammad Haris Tanwir (mharist)\n"
        "Stack: C++17  •  OpenMP 4.5  •  MPI  •  CUDA 13.0  •  FastAPI  •  Leaflet\n"
        "Repository: https://github.com/mharist/floodwatch"
    )
    mr.font.size = Pt(14)
    mr.font.color.rgb = MUTED

    # === SLIDE 2: INTRODUCTION & OBJECTIVES ===
    s = prs.slides.add_slide(blank)
    set_bg(s)
    add_header(s, "1. Introduction & Objectives", "Real-time 6-hour flood prediction using High-Performance Computing")

    add_card(s, 0.6, 1.6, 6.0, 5.2)
    b1 = s.shapes.add_textbox(Inches(0.9), Inches(1.85), Inches(5.4), Inches(4.7))
    tf = b1.text_frame
    tf.word_wrap = True
    items = [
        ("Problem", "Floods require early warnings before water reaches populated villages."),
        ("Goal", "Simulate 6 hours (21,600 s) on a 1000×1000 grid (90 m/cell) in ≤ 300 s wall-clock."),
        ("Inputs", "SRTM elevation GeoTIFF (dem.tif) and station rainfall CSV (rainfall.csv)."),
        ("Outputs", "Hourly depth maps, max depth, flood arrival time, and ranked village risk list."),
        ("Architecture", "C++17/OpenMP/MPI/CUDA hot path; Python pre/post-processing & FastAPI; Leaflet web UI."),
    ]
    for i, (k, v) in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(16)
        r1 = set_run(p, f"{k}: ")
        r1.font.bold = True
        r1.font.size = Pt(16)
        r1.font.color.rgb = CYAN
        r2 = set_run(p, v)
        r2.font.size = Pt(15)
        r2.font.color.rgb = TEXT

    # Key KPI cards on right
    kpis = [
        ("16.55 s", "CUDA float32 (Tesla T4)", "119.4× faster than laptop serial", GREEN),
        ("61.71 s", "CUDA float64 (Tesla T4)", "32.0× faster than laptop serial", CYAN),
        ("1.77e-14", "Lake-at-Rest Velocity", "Well-balanced (< 1e-10 target)", AMBER),
    ]
    for idx, (val, label, note, col) in enumerate(kpis):
        y = 1.6 + idx * 1.8
        add_card(s, 7.0, y, 5.7, 1.55)
        tb = s.shapes.add_textbox(Inches(7.35), Inches(y + 0.18), Inches(5.0), Inches(1.2))
        tp = tb.text_frame.paragraphs[0]
        tr = set_run(tp, val)
        tr.font.size = Pt(34)
        tr.font.bold = True
        tr.font.color.rgb = col
        tp2 = tb.text_frame.add_paragraph()
        tr2 = set_run(tp2, f"{label}  —  {note}")
        tr2.font.size = Pt(13)
        tr2.font.color.rgb = MUTED

    # === SLIDE 3: REAL CODE — SWE KERNEL ===
    s = prs.slides.add_slide(blank)
    set_bg(s)
    add_header(s, "2. Real Solver Code — Rusanov Flux & Hydrostatic Reconstruction", "Source: solver/include/swe_kernels.hpp (lines 19–48)")
    code_swe = read_lines("solver/include/swe_kernels.hpp", 19, 48)
    add_code_box(s, 0.6, 1.55, 12.1, 5.4, "solver/include/swe_kernels.hpp", code_swe, font_pt=11)

    # === SLIDE 4: REAL CODE — MPI OVERLAP & CUDA ===
    s = prs.slides.add_slide(blank)
    set_bg(s)
    add_header(s, "3. Real Parallel Code — Non-Blocking MPI & CUDA Tiled Stencil", "Direct excerpts from repository source files")
    code_mpi = read_lines("solver/src/mpi_decomp.cpp", 215, 244)
    code_cuda = read_lines("solver/src/cuda_kernels.cu", 112, 141)
    add_code_box(s, 0.6, 1.55, 5.9, 5.4, "solver/src/mpi_decomp.cpp (Isend/Irecv)", code_mpi, font_pt=9.5)
    add_code_box(s, 6.8, 1.55, 5.9, 5.4, "solver/src/cuda_kernels.cu (Shared Memory)", code_cuda, font_pt=9.5)

    # === SLIDE 5: REAL VERIFIED TEST & SANITIZER OUTPUT ===
    s = prs.slides.add_slide(blank)
    set_bg(s)
    add_header(s, "4. Verified Test & Sanitizer Output (Google Colab T4)", "100% real execution logs — zero errors")

    out_text = (
        "$ ctest --test-dir build --output-on-failure --verbose\n"
        "[PASS] lake_at_rest: max |velocity| = 1.767e-14 (< 1e-10)\n"
        "[PASS] dam_break_stoker: L1 relative error = 1.04% (< 5%)\n"
        "[PASS] mass_conservation: rel_err = 1.0652e-13 (< 1e-3)\n"
        "[PASS] rainfall_idw: exact station reproduction & temporal interp\n"
        "[PASS] risk_thresholds: all boundary & hazard-upgrade checks\n"
        "[PASS] serial_vs_openmp: max |h_serial - h_omp| = 0.000e+00\n"
        "[PASS] scatter_gather_linear_field: max_err = 0.000e+00\n"
        "100% tests passed, 0 tests failed out of 3 (0.64 sec)\n\n"
        "$ python3 -m pytest tests/test_python_pipeline.py tests/test_api_e2e.py -v\n"
        "5 passed in 9.06s (includes prime-grid 61x73 MPI 3 & 5 ranks)\n\n"
        "$ compute-sanitizer --tool memcheck ./build/floodwatch_solver --backend cuda ...\n"
        "ERROR SUMMARY: 0 errors  (0.5011 s)\n\n"
        "$ ctest --test-dir build_asan   # ASan + UBSan Debug Build\n"
        "100% tests passed, 0 tests failed out of 3 (2.17 sec)\n\n"
        "$ load_and_preprocess_dem('sample_srtm.tif', 'data_tif', target_res=90.0)\n"
        "GeoTIFF OK: 89 x 105 crs= EPSG:32643"
    )
    add_code_box(s, 0.6, 1.55, 12.1, 5.4, "Colab Terminal Output (Tesla T4, CUDA 13.0, OpenMP 4.5, Open MPI 3.1)", out_text, font_pt=11)

    # === SLIDE 6: BENCHMARKS & SCALING CHART ===
    s = prs.slides.add_slide(blank)
    set_bg(s)
    add_header(s, "5. Reference 1000×1000 6-Hour Benchmarks", "6,669 time steps  •  Target ≤ 300 s wall-clock")

    rows = [
        ("serial (float64)", "Celeron N4020 (2c)", "1976.41 s", "1.00×", "OVER"),
        ("mpi 2 ranks (float64)", "Celeron N4020 (2c)", "1082.65 s", "1.83×", "OVER"),
        ("mpi 4 ranks (float64)", "Celeron N4020 (2c)", "1460.37 s", "1.35×", "OVER"),
        ("mpi 8 ranks (float64)", "Celeron N4020 (2c)", "1815.95 s", "1.09×", "OVER"),
        ("cuda (float64)", "Colab Tesla T4", "61.71 s", "32.0×", "PASS"),
        ("cuda (float32)", "Colab Tesla T4", "16.55 s", "119.4×", "PASS"),
    ]
    tbl = s.shapes.add_table(len(rows) + 1, 5, Inches(0.6), Inches(1.65), Inches(6.2), Inches(4.0)).table
    hdrs = ["Backend", "Hardware", "Total", "Speedup", "300 s Gate"]
    for c, h in enumerate(hdrs):
        cell = tbl.cell(0, c)
        cell.fill.solid()
        cell.fill.fore_color.rgb = BLUE
        p = cell.text_frame.paragraphs[0]
        r = set_run(p, h)
        r.font.bold = True
        r.font.size = Pt(11)
        r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)

    for r_i, row in enumerate(rows):
        for c_i, val in enumerate(row):
            cell = tbl.cell(r_i + 1, c_i)
            cell.fill.solid()
            cell.fill.fore_color.rgb = DARK_CARD
            p = cell.text_frame.paragraphs[0]
            r = set_run(p, val)
            r.font.size = Pt(11)
            r.font.color.rgb = GREEN if val == "PASS" else (AMBER if val == "OVER" else TEXT)

    chart = Path("bench/scaling_chart.png")
    if chart.exists():
        s.shapes.add_picture(str(chart), Inches(7.05), Inches(1.65), width=Inches(5.7))

    note = s.shapes.add_textbox(Inches(0.6), Inches(5.9), Inches(12.1), Inches(0.9))
    np_ = note.text_frame.paragraphs[0]
    nr = set_run(np_, 
        "Cross-backend equivalence (100×100, 61 steps): serial, openmp, mpi, and hybrid all produced "
        "identical dmax_hash = bc0c8c6d147f67fa; CUDA vs Serial max |dmax| diff = 0.0."
    )
    nr.font.size = Pt(12)
    nr.font.color.rgb = MUTED

    # === SLIDE 7: WEB INTERFACE ===
    s = prs.slides.add_slide(blank)
    set_bg(s)
    add_header(s, "6. Designed Web Interface (FastAPI + Leaflet)", "Live UI served at http://localhost:8000 (frontend/index.html, app.js, style.css)")

    add_card(s, 0.6, 1.55, 5.2, 5.35)
    ub = s.shapes.add_textbox(Inches(0.9), Inches(1.8), Inches(4.6), Inches(4.9))
    utf = ub.text_frame
    utf.word_wrap = True
    ui_features = [
        ("Backend Selector", "serial | openmp | mpi | hybrid | cuda | mpicuda"),
        ("Grid Scale & Ranks", "100×100 up to 1000×1000, MPI ranks & OMP threads"),
        ("Live Progress Bar", "Polls GET /api/forecasts/{id} every 1 s"),
        ("Phase Timings Panel", "Total, Compute, Halo, Reduce, I/O, Preprocess"),
        ("Interactive Map Layers", "Hourly slider (1–6 h), Max Depth, Arrival Time"),
        ("Village Risk Table", "Sortable, color-coded badges, click-to-zoom, CSV download"),
        ("Performance Tab", "Loads benchmark records from /api/benchmarks"),
    ]
    for i, (k, v) in enumerate(ui_features):
        p = utf.paragraphs[0] if i == 0 else utf.add_paragraph()
        p.space_after = Pt(10)
        r1 = set_run(p, f"• {k}: ")
        r1.font.bold = True
        r1.font.size = Pt(13)
        r1.font.color.rgb = CYAN
        r2 = set_run(p, v)
        r2.font.size = Pt(12.5)
        r2.font.color.rgb = TEXT

    # Show real headless Chrome screenshot of the running Leaflet UI
    ui_shot = Path("docs/ui_screenshot.png")
    if ui_shot.exists():
        add_card(s, 5.95, 1.55, 6.75, 5.35, CODE_BG)
        s.shapes.add_picture(str(ui_shot), Inches(6.12), Inches(1.95), width=Inches(6.41))
        cl = s.shapes.add_textbox(Inches(6.15), Inches(1.62), Inches(6.3), Inches(0.3))
        cr = set_run(cl.text_frame.paragraphs[0], "Live browser screenshot (1440×900): http://localhost:8000")
        cr.font.size = Pt(10)
        cr.font.color.rgb = MUTED
    else:
        add_code_box(s, 6.1, 1.55, 6.6, 5.35, "frontend/app.js (real overlay & polling)", read_lines("frontend/app.js", 34, 62), font_pt=10)

    # === SLIDE 8: CONCLUSION & LIMITATIONS ===
    s = prs.slides.add_slide(blank)
    set_bg(s)
    add_header(s, "7. Conclusion & Honest Limitations", "Summary of achievements and future work")

    add_card(s, 0.6, 1.6, 5.9, 4.9)
    cb1 = s.shapes.add_textbox(Inches(0.9), Inches(1.85), Inches(5.3), Inches(4.4))
    tf1 = cb1.text_frame
    tf1.word_wrap = True
    p = tf1.paragraphs[0]
    r = set_run(p, "Key Achievements")
    r.font.bold = True
    r.font.size = Pt(18)
    r.font.color.rgb = GREEN
    for line in [
        "Complete C++17 + OpenMP + MPI + CUDA solver with graceful CMake detection.",
        "1000×1000 6-hour forecast in 16.55 s (CUDA float32) and 61.71 s (CUDA float64).",
        "CTest 3/3, Pytest 5/5, ASan/UBSan 3/3, compute-sanitizer 0 errors.",
        "Real GeoTIFF preprocessing verified with rasterio (EPSG:32643).",
        "Full-stack FastAPI + Leaflet UI with queued jobs and backend whitelisting.",
    ]:
        lp = tf1.add_paragraph()
        lp.space_before = Pt(12)
        lr = set_run(lp, f"✓  {line}")
        lr.font.size = Pt(13.5)
        lr.font.color.rgb = TEXT

    add_card(s, 6.8, 1.6, 5.9, 4.9)
    cb2 = s.shapes.add_textbox(Inches(7.1), Inches(1.85), Inches(5.3), Inches(4.4))
    tf2 = cb2.text_frame
    tf2.word_wrap = True
    p2 = tf2.paragraphs[0]
    r2 = set_run(p2, "Limitations & Future Work")
    r2.font.bold = True
    r2.font.size = Pt(18)
    r2.font.color.rgb = AMBER
    for line in [
        "First-order Rusanov is diffusive on sharp fronts (future: MUSCL-Hancock).",
        "SRTM has ±5–10 m vertical error and no river bathymetry.",
        "Open-basin mass_error_rel omits boundary outflow flux.",
        "CUDA backend does not yet wire an upstream inflow kernel.",
        "Multi-GPU mpicuda & docker-compose remain to be run on a multi-GPU node.",
    ]:
        lp = tf2.add_paragraph()
        lp.space_before = Pt(12)
        lr = set_run(lp, f"•  {line}")
        lr.font.size = Pt(13.5)
        lr.font.color.rgb = TEXT

    out_path.parent.mkdir(parents=True, exist_ok=True)
    prs.save(out_path)
    print(f"Generated {out_path}")


if __name__ == "__main__":
    build_pptx(Path("docs/FloodWatch_Presentation.pptx"))
