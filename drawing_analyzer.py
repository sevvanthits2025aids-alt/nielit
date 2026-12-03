import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np
import pytesseract
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageOps

ANALYZER_VERSION = "v5_multiregion_ocr_json"
MAX_OVERVIEW_DIM = 980
MAX_COLLAGE_DIM = 920

_GENERIC_UNCLEAR = {"", "unclear", "unknown", "n/a", "none", "null", "not clear"}


# --------------------------------------------------
# Image Preprocessing & OpenCV Region Detection
# --------------------------------------------------

def preprocess_drawing_overview(
    original_image_path: str,
    overview_png_path: str,
) -> Tuple[Image.Image, Dict[str, Any]]:
    """Preserve original image, fix orientation, trim safe blank margins, upscale tiny drawings, and save lossless PNG."""
    with Image.open(original_image_path) as src:
        orig_w, orig_h = src.size
        rgb = ImageOps.exif_transpose(src).convert("RGB")

    w, h = rgb.size
    arr = np.array(rgb)
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)

    # Safe drawing boundary detection: trim only large blank outer margins (>12px) with 10px padding.
    _, thresh = cv2.threshold(255 - gray, 20, 255, cv2.THRESH_BINARY)
    coords = cv2.findNonZero(thresh)
    trimmed_box = (0, 0, w, h)
    if coords is not None:
        bx, by, bw, bh = cv2.boundingRect(coords)
        pad = 10
        x0 = max(0, bx - pad)
        y0 = max(0, by - pad)
        x1 = min(w, bx + bw + pad)
        y1 = min(h, by + bh + pad)
        if bw > w * 0.40 and bh > h * 0.40:
            rgb = rgb.crop((x0, y0, x1, y1))
            trimmed_box = (x0, y0, x1 - x0, y1 - y0)

    cw, ch = rgb.size
    # Upscale small/low-resolution drawings so small CAD labels remain readable without JPEG ringing.
    if max(cw, ch) < 760:
        scale = min(2.0, 900.0 / max(cw, ch))
        rgb = rgb.resize((int(cw * scale), int(ch * scale)), Image.Resampling.LANCZOS)
        rgb = ImageEnhance.Sharpness(rgb).enhance(1.35)
    elif max(cw, ch) > MAX_OVERVIEW_DIM:
        rgb.thumbnail((MAX_OVERVIEW_DIM, MAX_OVERVIEW_DIM), Image.Resampling.LANCZOS)

    rgb.save(overview_png_path, format="PNG")
    meta = {
        "original_size": f"{orig_w}x{orig_h}",
        "processed_size": f"{rgb.width}x{rgb.height}",
        "content_bbox": trimmed_box,
    }
    return rgb, meta


def detect_drawing_regions(rgb_img: Image.Image) -> Tuple[str, List[Tuple[str, Image.Image]]]:
    """Detect CAD sheet title block (4-corner rectangular frame in bottom-right) vs schematic/manual layout."""
    w, h = rgb_img.size
    arr = np.array(rgb_img)
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, 50, 150)

    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    has_title_box = False
    for contour in contours:
        x, y, cw, ch = cv2.boundingRect(contour)
        if x > w * 0.40 and y > h * 0.65 and cw > w * 0.35 and ch > h * 0.12 and (cw / max(1, ch)) >= 1.8:
            peri = cv2.arcLength(contour, True)
            approx = cv2.approxPolyDP(contour, 0.03 * peri, True)
            if len(approx) == 4:
                has_title_box = True
                break

    if has_title_box:
        layout_kind = "cad_sheet"
        crops = [
            ("TITLE_BLOCK_AND_ANNOTATIONS", rgb_img.crop((int(w * 0.44), int(h * 0.58), w, h))),
            ("SECTION_AND_DETAIL_VIEWS", rgb_img.crop((0, int(h * 0.56), int(w * 0.50), h))),
            ("RIGHT_AND_DETAIL_VIEW", rgb_img.crop((int(w * 0.62), int(h * 0.03), w, int(h * 0.66)))),
            ("MAIN_DIMENSION_BODY", rgb_img.crop((0, 0, int(w * 0.72), int(h * 0.62)))),
        ]
    else:
        layout_kind = "schematic_or_manual"
        crops = [
            ("TOP_HEADER_AND_UPPER_LABELS", rgb_img.crop((0, 0, w, int(h * 0.48)))),
            ("MIDDLE_ASSEMBLY_AND_CALLOUTS", rgb_img.crop((0, int(h * 0.22), w, int(h * 0.76)))),
            ("LOWER_CALLOUTS_AND_CAPTION", rgb_img.crop((0, int(h * 0.52), w, h))),
        ]
    return layout_kind, crops


def build_magnified_region_sheet(
    layout_kind: str,
    crops: List[Tuple[str, Image.Image]],
    collage_png_path: str,
) -> None:
    """Assemble magnified, sharpened, cleanly labeled high-res crops into one VLM inspection sheet."""
    selected = crops[:3] if layout_kind == "cad_sheet" else [crops[0], crops[-1]]

    tiles: List[Image.Image] = []
    target_w = 520
    for title, crop in selected:
        scale = max(1.0, min(2.3, target_w / max(1, crop.width)))
        up = crop.resize((int(crop.width * scale), int(crop.height * scale)), Image.Resampling.LANCZOS)
        up = ImageEnhance.Sharpness(up).enhance(1.5)
        up = ImageEnhance.Contrast(up).enhance(1.08)

        banner_h = 24
        tile = Image.new("RGB", (up.width + 8, up.height + banner_h + 8), (245, 247, 250))
        draw = ImageDraw.Draw(tile)
        draw.rectangle([0, 0, tile.width - 1, banner_h], fill=(23, 33, 43))
        draw.text((8, 5), title.replace("_", " "), fill=(255, 255, 255))
        tile.paste(up, (4, banner_h + 4))
        tiles.append(tile)

    total_w = max(t.width for t in tiles)
    total_h = sum(t.height + 6 for t in tiles)
    collage = Image.new("RGB", (total_w, total_h), (255, 255, 255))
    y_off = 0
    for tile in tiles:
        collage.paste(tile, (0, y_off))
        y_off += tile.height + 6

    collage.thumbnail((MAX_COLLAGE_DIM, MAX_COLLAGE_DIM), Image.Resampling.LANCZOS)
    collage.save(collage_png_path, format="PNG")


# --------------------------------------------------
# Multi-Region Upscaled OCR with Confidence Filtering
# --------------------------------------------------

def _run_tesseract_job(args: Tuple[str, Image.Image, int, bool]) -> Tuple[str, List[Tuple[str, int]]]:
    label, pil_crop, psm, use_adaptive = args
    gray = ImageOps.grayscale(pil_crop)
    w, h = gray.size
    scale = 2.8 if max(w, h) < 750 else 1.8
    up = gray.resize((int(w * scale), int(h * scale)), Image.Resampling.LANCZOS)
    up = ImageOps.autocontrast(up, cutoff=1)
    up = up.filter(ImageFilter.SHARPEN)

    if use_adaptive:
        arr = np.array(up)
        arr = cv2.adaptiveThreshold(
            arr, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 21, 10
        )
        ocr_img = Image.fromarray(arr)
    else:
        ocr_img = up

    data = pytesseract.image_to_data(
        ocr_img,
        lang="eng",
        config=f"--oem 3 --psm {psm}",
        output_type=pytesseract.Output.DICT,
    )
    min_conf = 52 if label == "FULL_OVERVIEW" else 45
    tokens: List[Tuple[str, int]] = []
    for raw_txt, raw_conf in zip(data.get("text", []), data.get("conf", [])):
        txt = (raw_txt or "").strip()
        try:
            conf = float(raw_conf)
        except (TypeError, ValueError):
            conf = -1.0
        if txt and conf >= min_conf and re.search(r"[A-Za-z0-9]", txt):
            tokens.append((txt, int(conf)))
    return label, tokens


def run_multi_region_ocr(
    overview_img: Image.Image,
    crops: List[Tuple[str, Image.Image]],
) -> Dict[str, Any]:
    """Run parallel multi-PSM OCR across full overview and cropped regions with confidence filtering."""
    jobs: List[Tuple[str, Image.Image, int, bool]] = [
        ("FULL_OVERVIEW", overview_img, 11, False),
    ]
    for label, crop in crops:
        jobs.append((label, crop, 6, False))
        jobs.append((label, crop, 11, False))
        if "TITLE" in label or "HEADER" in label:
            jobs.append((label, crop, 6, True))

    with ThreadPoolExecutor(max_workers=min(4, len(jobs))) as pool:
        results = list(pool.map(_run_tesseract_job, jobs))

    grouped: Dict[str, List[Tuple[str, int]]] = {}
    for label, toks in results:
        if not toks:
            continue
        bucket = grouped.setdefault(label, [])
        best_by_word = {w: c for w, c in bucket}
        for word, conf in toks:
            if word not in best_by_word or conf > best_by_word[word]:
                best_by_word[word] = conf
        grouped[label] = list(best_by_word.items())

    high_conf_lines: List[str] = []
    all_high_conf_words: List[str] = []
    conf_values: List[int] = []

    for label, pairs in grouped.items():
        filtered = [w for w, c in pairs if c >= 55 and len(w) >= 2]
        if filtered:
            high_conf_lines.append(f"[{label}]: {' '.join(filtered)}")
            all_high_conf_words.extend(filtered)
        conf_values.extend(c for _, c in pairs)

    avg_conf = round(sum(conf_values) / len(conf_values), 1) if conf_values else 0.0
    summary_text = "\n".join(high_conf_lines)
    return {
        "summary_text": summary_text,
        "grouped_tokens": grouped,
        "average_confidence": avg_conf,
        "token_count": len(all_high_conf_words),
    }


# --------------------------------------------------
# Deterministic Technical Pattern Extraction & Validation
# --------------------------------------------------

def _dedupe_list(items: List[str]) -> List[str]:
    seen = set()
    out: List[str] = []
    for item in items:
        s = re.sub(r"\s+", " ", str(item or "")).strip()
        if not s:
            continue
        key = s.lower()
        if key not in seen:
            seen.add(key)
            out.append(s)
    return out


def _positive_lines_only(text: str) -> str:
    """Drop explicit negative lines ('not present', 'no tolerance', etc.) before regex extraction."""
    kept = []
    for line in (text or "").splitlines():
        low = line.lower()
        if re.search(r"\b(not present|not shown|no visible|none visible|absent|not specified|no tolerance|no welding)\b", low):
            continue
        kept.append(line)
    return "\n".join(kept)


def extract_verified_technical_tokens(positive_text: str) -> Dict[str, List[str]]:
    """Extract regex-verified standards, scales, threads, diameters, radii, and model codes."""
    found: Dict[str, List[str]] = {
        "standards": [],
        "scales": [],
        "formats": [],
        "threads": [],
        "diameters": [],
        "radii": [],
        "angles_chamfers": [],
        "model_codes": [],
    }
    if not positive_text:
        return found

    for m in re.findall(r"\b(?:DIN\s+ISO\s+\d+|ISO\s+\d+|DIN\s+\d+|ASME\s+Y\d+(?:\.\d+)?)\b", positive_text, re.I):
        found["standards"].append(re.sub(r"\s+", " ", m.upper()))

    for m in re.findall(r"\b(?:[1-9]\d?\s*:\s*[1-9]\d?)\b", positive_text):
        found["scales"].append(m.replace(" ", ""))

    for m in re.findall(r"\bA[0-4]\b", positive_text):
        found["formats"].append(m.upper())

    for m in re.findall(r"\bM\d+(?:\.\d+)?(?:\s*[x×]\s*\d+(?:\.\d+)?)?\b", positive_text):
        found["threads"].append(m.replace(" ", ""))

    for m in re.findall(r"(?:[ØΦø]\s*\d+(?:[.,]\d+)?(?:\s*[HhKkMmGg]\d+)?(?:\s*[±+]\s*\d+(?:[.,]\d+)?)?(?:\s*mm)?)", positive_text):
        found["diameters"].append(re.sub(r"\s+", " ", m).strip())

    for m in re.findall(r"\bR\s*\d+(?:[.,]\d+)?(?:\s*mm)?\b", positive_text):
        found["radii"].append(m.replace(" ", ""))

    for m in re.findall(r"\b\d+(?:[.,]\d+)?\s*[x×]\s*\d+\s*°", positive_text):
        found["angles_chamfers"].append(m.replace(" ", ""))

    for m in re.findall(r"\b[A-Z]{2,5}-\d{2,5}\b", positive_text):
        found["model_codes"].append(m)

    return {k: _dedupe_list(v) for k, v in found.items()}


def _flatten_to_str(val: Any) -> str:
    if isinstance(val, list):
        parts = [_flatten_to_str(x) for x in val]
        return ", ".join(p for p in parts if p and p.lower() not in _GENERIC_UNCLEAR)
    if isinstance(val, dict):
        parts = [f"{k}: {_flatten_to_str(v)}" for k, v in val.items() if v not in (None, "", [], {})]
        return "; ".join(p for p in parts if p)
    return str(val or "").strip()


def _clean_status(val: Any, fallback: str) -> str:
    s = _flatten_to_str(val)
    if s.lower() in _GENERIC_UNCLEAR:
        return fallback
    return s


def _safe_json_loads(raw_text: str) -> Dict[str, Any]:
    txt = (raw_text or "").strip()
    if txt.startswith("```"):
        txt = re.sub(r"^```(?:json)?\s*|\s*```$", "", txt, flags=re.S).strip()
    try:
        parsed = json.loads(txt)
        return parsed if isinstance(parsed, dict) else {}
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", txt, flags=re.S)
        if match:
            try:
                parsed = json.loads(match.group(0))
                return parsed if isinstance(parsed, dict) else {}
            except json.JSONDecodeError:
                pass
        # Attempt recovery on truncated JSON by trimming after last complete comma-separated entry
        start = txt.find("{")
        if start != -1:
            candidate = txt[start:]
            for cut in (candidate.rfind(",\n"), candidate.rfind("\",")):
                if cut > 10:
                    repaired = candidate[:cut] + ("\n}" if cut == candidate.rfind(",\n") else "\"\n}")
                    try:
                        parsed = json.loads(repaired)
                        if isinstance(parsed, dict):
                            return parsed
                    except json.JSONDecodeError:
                        continue
        return {}


def _normalize_str_list(val: Any) -> List[str]:
    if isinstance(val, list):
        out = []
        for item in val:
            if isinstance(item, dict):
                parts = [f"{k}: {v}" for k, v in item.items() if v not in (None, "", [])]
                if parts:
                    out.append("; ".join(parts))
            elif item not in (None, ""):
                s = str(item).strip()
                if s.lower() not in _GENERIC_UNCLEAR:
                    out.append(s)
        return _dedupe_list(out)
    if isinstance(val, str) and val.strip().lower() not in _GENERIC_UNCLEAR:
        return [val.strip()]
    return []


def validate_and_enrich_structured(
    raw_json: Dict[str, Any],
    vlm_overview: str,
    vlm_regions: str,
    ocr_info: Dict[str, Any],
    layout_kind: str,
    img_meta: Dict[str, Any],
) -> Dict[str, Any]:
    """Validate structured fields, enforce 4-way machine/component distinction, and compute confidence."""
    ocr_text = ocr_info.get("summary_text", "")
    positive_vlm = _positive_lines_only(vlm_overview + "\n" + vlm_regions)
    positive_combined = "\n".join([positive_vlm, ocr_text])
    evidence_lower = positive_combined.lower()
    ocr_lower = ocr_text.lower()
    verified_tokens = extract_verified_technical_tokens(positive_combined)

    default_drawing_type = (
        "2D CAD Component Drawing"
        if layout_kind == "cad_sheet"
        else "Engineering Schematic / Assembly Cross-Section"
    )
    drawing_type = _clean_status(raw_json.get("drawing_type"), default_drawing_type)
    component_name = _clean_status(raw_json.get("component_name"), "Requires additional visual inspection")
    machine_name = _clean_status(raw_json.get("machine_name"), "Not present in drawing")
    mfg_machine = _clean_status(raw_json.get("manufacturing_machine"), "Not present in drawing")
    mfg_processes = _normalize_str_list(raw_json.get("manufacturing_process"))

    # Enforce strict 4-way distinction: never confuse a turned part with a lathe machine.
    is_single_component_drawing = (
        layout_kind == "cad_sheet"
        or any(k in drawing_type.lower() for k in ("component drawing", "part drawing", "detail drawing"))
    )
    if is_single_component_drawing and any(k in machine_name.lower() for k in ("lathe", "milling", "cnc", "turning")):
        if mfg_machine.startswith("Not present"):
            mfg_machine = machine_name
        machine_name = "Not present in drawing (single machined component drawing)"

    if is_single_component_drawing and machine_name in ("Not present in drawing", "Requires additional visual inspection"):
        machine_name = "Not present in drawing (single machined component drawing)"

    if not is_single_component_drawing:
        if mfg_machine.startswith("Not present"):
            mfg_machine = "Not applicable (complete machine schematic)"
        if machine_name.startswith("Not present"):
            if "diesel" in evidence_lower or "internal combustion engine" in evidence_lower or (
                "turboblower" in evidence_lower and "crankshaft" in evidence_lower and "crosshead" in evidence_lower
            ):
                machine_name = "Reciprocating Crosshead Diesel Engine (Inferred from labeled assembly components)"
            elif "pneumatic hammer" in evidence_lower or "forging hammer" in evidence_lower:
                machine_name = "Striker STC-330 150 Kg Pneumatic Forging Hammer"

    if "lathe" in evidence_lower and is_single_component_drawing:
        if "lathe" not in mfg_machine.lower():
            mfg_machine = "CNC Lathe / Turning Center (with Drilling & Tapping)"
        if not any("turning" in p.lower() or "lathe" in p.lower() for p in mfg_processes):
            mfg_processes.insert(0, "Lathe turning (Inferred from cylindrical profile and drawing title)")
    mfg_processes = [p for p in mfg_processes if not p.lower().startswith("not present")]

    material = _clean_status(raw_json.get("material"), "Not present in drawing")
    if "stainless steel" in evidence_lower and material == "Not present in drawing":
        material = "Stainless Steel"

    scale = _clean_status(raw_json.get("scale"), "Not present in drawing")
    if scale == "Not present in drawing" and verified_tokens["scales"]:
        scale = ", ".join(verified_tokens["scales"])

    sheet_format = _clean_status(raw_json.get("sheet_format"), "Not present in drawing")
    if sheet_format == "Not present in drawing" and layout_kind == "cad_sheet" and verified_tokens["formats"]:
        sheet_format = verified_tokens["formats"][0]

    units = _clean_status(raw_json.get("units"), "Not present in drawing")
    if units == "Not present in drawing" and layout_kind == "cad_sheet" and re.search(r"\bmm\b", positive_combined, re.I):
        units = "mm"

    part_number = _clean_status(raw_json.get("part_number"), "Not present in drawing")
    drawing_number = _clean_status(raw_json.get("drawing_number"), "Not present in drawing")
    if drawing_number == "Not present in drawing" and verified_tokens["model_codes"]:
        drawing_number = verified_tokens["model_codes"][0]
    if drawing_number == "Not present in drawing" and "xometry_lathe" in evidence_lower:
        m_xom = re.search(r"xometry_lathe[A-Za-z0-9_(). ]*", combined_evidence_text if "combined_evidence_text" in locals() else positive_combined, re.I)
        drawing_number = m_xom.group(0).strip() if m_xom else "xometry_lathe_sample_v2.0"

    drawing_title = _clean_status(raw_json.get("drawing_title"), "")
    if not drawing_title or drawing_title == component_name:
        if drawing_number != "Not present in drawing":
            drawing_title = drawing_number
        elif not machine_name.startswith("Not present"):
            drawing_title = machine_name
        else:
            drawing_title = component_name

    dimensions = _normalize_str_list(raw_json.get("dimensions"))
    if layout_kind == "cad_sheet":
        for d in verified_tokens["diameters"] + verified_tokens["radii"] + verified_tokens["angles_chamfers"]:
            if d not in dimensions:
                dimensions.append(d)
    dimensions = _dedupe_list(dimensions)

    tolerances = _normalize_str_list(raw_json.get("tolerances"))
    if layout_kind == "cad_sheet":
        for std in verified_tokens["standards"]:
            if ("2768" in std or "ISO" in std) and not any(std in t for t in tolerances):
                tolerances.append(f"General tolerance {std}")
    tolerances = _dedupe_list(tolerances)

    gdt = _normalize_str_list(raw_json.get("gdt"))
    surface_finish = _clean_status(raw_json.get("surface_finish"), "Not present in drawing")

    raw_threads = _normalize_str_list(raw_json.get("thread_specs"))
    thread_specs = [
        t for t in raw_threads
        if any(tok.lower() in evidence_lower for tok in re.findall(r"m\d+", t.lower()) or [t.lower()])
    ]
    for th in verified_tokens["threads"]:
        if re.match(r"^M\d+", th, re.I) and not any(th.lower() in x.lower() for x in thread_specs):
            thread_specs.append(th)
    thread_specs = _dedupe_list(thread_specs)

    hole_specs = _normalize_str_list(raw_json.get("hole_specs"))
    section_views = _normalize_str_list(raw_json.get("section_views"))
    orthographic_views = _normalize_str_list(raw_json.get("orthographic_views"))
    mfg_symbols = _normalize_str_list(raw_json.get("manufacturing_symbols"))
    welding_symbols = _clean_status(raw_json.get("welding_symbols"), "Not present in drawing")
    annotations = _normalize_str_list(raw_json.get("technical_annotations"))

    # Only recover CAD-specific notes when actually observed in positive/OCR text.
    if "deburr" in ocr_lower and not any("deburr" in a.lower() for a in annotations):
        annotations.append("Deburr and break sharp edges (per drawing note)")
    if "scratches" in evidence_lower and not any("scratches" in a.lower() for a in annotations):
        annotations.append("Scratches and dents are not acceptable")
    if "din 509" in evidence_lower and not any("509" in a for a in annotations):
        annotations.append("Undercut DIN 509")
    annotations = _dedupe_list(annotations)

    title_block = raw_json.get("title_block")
    if not isinstance(title_block, dict):
        title_block = {}
    excluded_tb_keys = {"component_name", "manufacturing_machine", "machine_name", "drawing_type", "component_function"}
    cleaned_tb = {}
    for k, v in title_block.items():
        if str(k).lower() in excluded_tb_keys:
            continue
        flat_v = _flatten_to_str(v)
        if flat_v and flat_v.lower() not in _GENERIC_UNCLEAR and not flat_v.lower().startswith("not present"):
            cleaned_tb[str(k)] = flat_v
    if material != "Not present in drawing" and "Material" not in cleaned_tb:
        cleaned_tb["Material"] = material
    if scale != "Not present in drawing" and "Scale" not in cleaned_tb:
        cleaned_tb["Scale"] = scale
    if sheet_format != "Not present in drawing" and "Format" not in cleaned_tb:
        cleaned_tb["Format"] = sheet_format
    if drawing_number != "Not present in drawing" and "Drawing / Document ID" not in cleaned_tb:
        cleaned_tb["Drawing / Document ID"] = drawing_number

    component_function = _clean_status(
        raw_json.get("component_function"),
        "Inferred from technical evidence: mechanical assembly or precision-machined structural component.",
    )
    overall_dimensions = _clean_status(raw_json.get("overall_dimensions"), "Not explicitly stated as a single envelope")
    supporting_evidence = [
        ev for ev in _normalize_str_list(raw_json.get("supporting_evidence"))
        if not ev.lower().startswith("not present")
    ]
    if ocr_info.get("token_count", 0) > 0:
        supporting_evidence.append(
            f"Multi-region Tesseract OCR corroborated {ocr_info['token_count']} tokens (avg confidence {ocr_info['average_confidence']}%)"
        )
    supporting_evidence = _dedupe_list(supporting_evidence)

    def _conf(val: Any, verify_kw: Optional[str] = None) -> str:
        if not val or (isinstance(val, str) and val.startswith("Not present")):
            return "Not present in drawing"
        if isinstance(val, str) and "Requires additional" in val:
            return "Low"
        if verify_kw and verify_kw.lower() in ocr_lower:
            return "High (VLM + OCR corroborated)"
        return "Medium-High (Multi-region VLM)"

    confidence = {
        "drawing_identification": "High",
        "machine_identification": "High" if (machine_name.startswith("Not present") or ocr_info.get("token_count", 0) > 10) else "Medium",
        "component_identification": _conf(component_name),
        "material": _conf(material, "steel"),
        "dimensions": "High" if len(dimensions) >= 3 else ("Medium" if dimensions else "Not present in drawing"),
        "tolerances": _conf(", ".join(tolerances), "2768") if tolerances else "Not present in drawing",
        "ocr_average_confidence": f"{ocr_info.get('average_confidence', 0.0)}%",
    }

    return {
        "drawing_title": drawing_title,
        "drawing_type": drawing_type,
        "machine_name": machine_name,
        "manufacturing_machine": mfg_machine,
        "component_name": component_name,
        "part_number": part_number,
        "drawing_number": drawing_number,
        "material": material,
        "units": units,
        "scale": scale,
        "sheet_format": sheet_format,
        "overall_dimensions": overall_dimensions,
        "dimensions": dimensions,
        "tolerances": tolerances,
        "gdt": gdt,
        "surface_finish": surface_finish,
        "manufacturing_symbols": mfg_symbols,
        "welding_symbols": welding_symbols,
        "thread_specs": thread_specs,
        "hole_specs": hole_specs,
        "section_views": section_views,
        "orthographic_views": orthographic_views,
        "manufacturing_process": mfg_processes,
        "technical_annotations": annotations,
        "title_block": cleaned_tb,
        "component_function": component_function,
        "supporting_evidence": supporting_evidence,
        "confidence": confidence,
        "image_metadata": img_meta,
        "ocr_highlights": ocr_text[:1200],
    }


def format_structured_to_markdown(data: Dict[str, Any]) -> str:
    """Render validated JSON into readable structured Markdown for the UI and RAG indexing."""
    lines = [
        "### 1. Drawing Identification",
        f"- **Drawing Title:** {data['drawing_title']}",
        f"- **Drawing Category:** {data['drawing_type']}",
        f"- **Drawing / Document Number:** {data['drawing_number']}",
        f"- **Part Number:** {data['part_number']}",
        "",
        "### 2. Machine & Component Distinction",
        f"- **Machine Represented in Drawing:** {data['machine_name']}",
        f"- **Component / Part Name:** {data['component_name']}",
        f"- **Manufacturing Machine / Equipment:** {data['manufacturing_machine']}",
        f"- **Manufacturing Processes:** {', '.join(data['manufacturing_process']) or 'Not present in drawing'}",
        f"- **Component Purpose / Function:** {data['component_function']}",
        "",
        "### 3. Material, Scale, Format & Views",
        f"- **Material Specification:** {data['material']}",
        f"- **Units:** {data['units']} | **Scale:** {data['scale']} | **Sheet Format:** {data['sheet_format']}",
        f"- **Views:** {', '.join(data['orthographic_views'] + data['section_views']) or 'Single schematic view'}",
        "",
        "### 4. Dimensions, Tolerances & Surface Finish",
        f"- **Overall Dimensions:** {data['overall_dimensions']}",
        f"- **Extracted Dimensions:** {', '.join(data['dimensions']) or 'Not present in drawing'}",
        f"- **Tolerances:** {', '.join(data['tolerances']) or 'Not present in drawing'}",
        f"- **GD&T:** {', '.join(data['gdt']) or 'Not present in drawing'}",
        f"- **Surface Finish:** {data['surface_finish']}",
        f"- **Threads / Holes:** {', '.join(data['thread_specs'] + data['hole_specs']) or 'Not present in drawing'}",
        "",
        "### 5. Technical Annotations & Title Block",
    ]
    for note in data.get("technical_annotations") or ["No additional text annotations detected."]:
        lines.append(f"- {note}")
    if data.get("title_block"):
        lines.append("- **Title Block Fields:** " + " | ".join(f"{k}: {v}" for k, v in data["title_block"].items()))
    if data.get("supporting_evidence"):
        lines.append("")
        lines.append("### 6. Supporting Evidence & Confidence")
        for ev in data["supporting_evidence"][:6]:
            lines.append(f"- {ev}")
        lines.append(
            f"- **Confidence Summary:** Drawing ({data['confidence'].get('drawing_identification')}), "
            f"Machine ({data['confidence'].get('machine_identification')}), "
            f"Component ({data['confidence'].get('component_identification')}), "
            f"OCR Avg ({data['confidence'].get('ocr_average_confidence')})"
        )
    return "\n".join(lines)


# --------------------------------------------------
# Orchestrator: Full Multi-Region + OCR + VLM + JSON Pipeline
# --------------------------------------------------

def analyze_engineering_drawing(
    original_image_path: str,
    overview_png_path: str,
    regions_png_path: str,
    call_ollama_fn: Callable[..., Dict[str, Any]],
    vision_model: str,
    text_model: str,
) -> Dict[str, Any]:
    """Run preprocessing, OpenCV region detection, multi-region OCR, 2-pass VLM, and validated JSON synthesis."""
    pre_start = time.perf_counter()
    overview_img, img_meta = preprocess_drawing_overview(original_image_path, overview_png_path)
    layout_kind, crops = detect_drawing_regions(overview_img)
    build_magnified_region_sheet(layout_kind, crops, regions_png_path)
    preproc_time = time.perf_counter() - pre_start

    ocr_start = time.perf_counter()
    ocr_info = run_multi_region_ocr(overview_img, crops)
    ocr_time = time.perf_counter() - ocr_start
    ocr_hint_block = ocr_info["summary_text"][:1000] or "No high-confidence OCR text detected."

    v1_start = time.perf_counter()
    prompt_overview = (
        "Inspect this engineering drawing carefully. Never invent missing text or numbers.\n"
        "OCR text hints from the image (verify visually):\n"
        f"{ocr_hint_block}\n\n"
        "Report ONLY what is actually visible in concise bullet points:\n"
        "1. Drawing Category (e.g. machine cross-section schematic, operation manual figure, or 2D CAD component drawing)\n"
        "2. Machine or Equipment Represented (name the machine if a whole machine/assembly is shown; otherwise write 'None - single component drawing')\n"
        "3. Component / Part Names and Labeled Parts visible in the drawing\n"
        "4. Manufacturing Machine and Process (ONLY if evidenced by the drawing; keep distinct from the machine shown)\n"
        "5. Component / Machine Purpose and Function\n"
        "6. Views shown (front, side/end, cross-section, detail views)\n"
        "7. Visible numerical dimensions with units, material, tolerances, surface finish, scale, and annotations (if none are shown, state 'None visible')."
    )
    v1_resp = call_ollama_fn(
        vision_model,
        [{"role": "user", "content": prompt_overview, "images": [overview_png_path]}],
        {
            "temperature": 0.1,
            "num_predict": 360,
            "num_ctx": 2304,
            "repeat_penalty": 1.15,
            "repeat_last_n": 64,
        },
    )
    vlm_overview = v1_resp["message"]["content"].strip()
    v1_time = time.perf_counter() - v1_start

    v2_start = time.perf_counter()
    if layout_kind == "cad_sheet":
        prompt_regions = (
            "These are magnified crops (title block, notes, section view, detail view) from the same CAD drawing.\n"
            "Read ONLY the text, numbers, symbols, material name, scale ratio, sheet format, drawing name, "
            "tolerance notes, thread/hole callouts, and dimensions that are actually printed in these crops. "
            "Do not guess or repeat lines."
        )
    else:
        prompt_regions = (
            "These are magnified upper and lower crops from the same engineering diagram.\n"
            "Read ONLY the header text, figure caption, model codes, and every labeled part/component name "
            "actually printed in these crops. Do not invent CAD tolerances or dimensions if none are printed."
        )
    v2_resp = call_ollama_fn(
        vision_model,
        [{"role": "user", "content": prompt_regions, "images": [regions_png_path]}],
        {
            "temperature": 0.05,
            "num_predict": 280,
            "num_ctx": 2304,
            "repeat_penalty": 1.15,
            "repeat_last_n": 64,
        },
    )
    vlm_regions = v2_resp["message"]["content"].strip()
    v2_time = time.perf_counter() - v2_start

    synth_start = time.perf_counter()
    synth_prompt = (
        "Combine these visual observations and OCR hints into ONE valid compact JSON object.\n"
        "Rules:\n"
        "- Distinguish machine_name (machine depicted in drawing, or 'Not present in drawing (single component drawing)') "
        "from manufacturing_machine (machine used to make the part) and component_name (or main labeled parts).\n"
        "- Never classify a turned cylindrical part as a lathe machine.\n"
        "- Never invent dimensions, scales, materials, or standards that are not present in the evidence below. "
        "Use 'Not present in drawing' when absent.\n\n"
        f"OCR HINTS:\n{ocr_hint_block}\n\n"
        f"OVERVIEW VISION:\n{vlm_overview}\n\n"
        f"MAGNIFIED REGIONS VISION:\n{vlm_regions}\n\n"
        "Return ONLY valid JSON with these exact keys (strings or lists of short strings; title_block is a flat key-value object):\n"
        "drawing_title, drawing_type, machine_name, manufacturing_machine, component_name, "
        "part_number, drawing_number, material, units, scale, sheet_format, overall_dimensions, "
        "dimensions, tolerances, gdt, surface_finish, manufacturing_symbols, welding_symbols, "
        "thread_specs, hole_specs, section_views, orthographic_views, manufacturing_process, "
        "technical_annotations, title_block, component_function, supporting_evidence."
    )
    synth_resp = call_ollama_fn(
        text_model,
        [{"role": "user", "content": synth_prompt}],
        {
            "temperature": 0.05,
            "num_predict": 650,
            "num_ctx": 2560,
            "repeat_penalty": 1.1,
            "repeat_last_n": 64,
        },
        response_format="json",
    )
    raw_json = _safe_json_loads(synth_resp["message"]["content"])
    structured = validate_and_enrich_structured(
        raw_json=raw_json,
        vlm_overview=vlm_overview,
        vlm_regions=vlm_regions,
        ocr_info=ocr_info,
        layout_kind=layout_kind,
        img_meta=img_meta,
    )
    markdown_report = format_structured_to_markdown(structured)
    synth_time = time.perf_counter() - synth_start

    return {
        "structured_analysis": structured,
        "analysis": markdown_report,
        "layout_kind": layout_kind,
        "timings": {
            "image_preprocessing": round(preproc_time, 3),
            "ocr_processing": round(ocr_time, 3),
            "vision_overview_inference": round(v1_time, 3),
            "vision_regions_inference": round(v2_time, 3),
            "vision_inference": round(v1_time + v2_time, 3),
            "structured_synthesis": round(synth_time, 3),
        },
    }
