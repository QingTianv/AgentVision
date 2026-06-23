"""AgentVision — OpenCV + BLIP + MinerU Image Recognition Pipeline

Three-stage local pipeline that bypasses Read tool and model vision limitations:
  1. OpenCV — Image quality analysis, enhancement, denoising, sharpening
  2. BLIP   — Local AI visual captioning (Salesforce/blip-image-captioning-base)
  3. MinerU — Cloud OCR text/table/formula extraction

Usage:
    python vision.py <image>                 # Enhance → visual description
    python vision.py <image> --character     # Deep character appearance analysis
    python vision.py <image> --ocr           # Enhance → OCR text extraction
    python vision.py <image> --full          # Full pipeline: description + OCR
    python vision.py <image> --info          # Image quality analysis only
    python vision.py <image> --enhance       # Heavy enhancement (low-quality images)
    python vision.py <image> --detail        # More detailed AI description
    python vision.py <image> -o ./output     # Save enhanced image

Setup:
    python -m venv venv && source venv/Scripts/activate
    pip install -r requirements.txt
    # OCR (no Node.js): irm https://cdn-mineru.openxlab.org.cn/open-api-cli/install.ps1 | iex

First run downloads BLIP model (~1GB) from HuggingFace. A China mirror
(hf-mirror.com) is used by default. To use HuggingFace directly:
    set HF_ENDPOINT=   (Windows cmd)   or   export HF_ENDPOINT=""   (bash)
"""
import sys
import os
import tempfile
import subprocess
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

import cv2
import numpy as np
from PIL import Image
from transformers import BlipProcessor, BlipForConditionalGeneration


# ── Environment ────────────────────────────────────────
if "HF_ENDPOINT" not in os.environ:
    os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

MODEL_ID = "Salesforce/blip-image-captioning-base"


# ── 1. OpenCV Preprocessing ────────────────────────────

def analyze_quality(img: np.ndarray) -> dict:
    """Analyze image quality: blur, brightness, contrast, resolution."""
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Blur detection — Laplacian variance (lower = blurrier)
    lap_var = cv2.Laplacian(gray, cv2.CV_64F).var()

    # Brightness & contrast
    mean, stddev = cv2.meanStdDev(gray)
    brightness = mean[0][0]
    contrast = stddev[0][0]

    return {
        "resolution": f"{w}x{h}",
        "blur_score": round(lap_var, 1),
        "blur_level": (
            "sharp" if lap_var > 500
            else "slightly blurry" if lap_var > 100
            else "very blurry"
        ),
        "brightness": round(brightness, 1),
        "brightness_level": (
            "normal" if 40 < brightness < 210
            else "too dark" if brightness <= 40
            else "too bright"
        ),
        "contrast": round(contrast, 1),
        "contrast_level": "normal" if contrast > 30 else "low contrast",
    }


def enhance(img: np.ndarray, heavy: bool = False) -> np.ndarray:
    """Enhance image: CLAHE contrast + denoise + sharpen."""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)

    # CLAHE — adaptive histogram equalization for uneven lighting
    clahe = cv2.createCLAHE(
        clipLimit=3.0 if heavy else 2.0,
        tileGridSize=(8, 8)
    )
    l = clahe.apply(l)
    enhanced = cv2.merge([l, a, b])
    enhanced = cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)

    # Denoise — edge-preserving
    if heavy:
        enhanced = cv2.fastNlMeansDenoisingColored(enhanced, None, 10, 10, 7, 21)
    else:
        enhanced = cv2.bilateralFilter(enhanced, 5, 50, 50)

    # Sharpen — unsharp mask
    blur = cv2.GaussianBlur(enhanced, (0, 0), 2.0 if heavy else 1.5)
    enhanced = cv2.addWeighted(
        enhanced, 2.0 if heavy else 1.5,
        blur, -1.0 if heavy else -0.5, 0
    )

    return enhanced


def ocr_prep(img: np.ndarray) -> np.ndarray:
    """OCR-specific prep: grayscale + adaptive threshold for maximum text clarity."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # CLAHE local contrast enhancement
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray = clahe.apply(gray)

    # Adaptive binarization
    binary = cv2.adaptiveThreshold(
        gray, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        11, 2
    )

    return cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR)


def load_and_preprocess(image_path: str, mode: str = "vision") -> tuple:
    """Load image and run the appropriate preprocessing pipeline.

    Modes:
        "vision" — light enhancement, for BLIP description
        "ocr"    — heavy enhancement + binarization, for MinerU OCR
        "heavy"  — heavy enhancement, for very low-quality images
        "none"   — no enhancement, return original
    """
    # cv2.imdecode supports CJK paths + more formats than PIL
    raw = cv2.imdecode(np.fromfile(image_path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if raw is None:
        raise ValueError(f"Cannot read image: {image_path}")

    info = analyze_quality(raw)

    if mode == "none":
        return raw, info
    elif mode == "ocr":
        enhanced = enhance(raw, heavy=True)
        enhanced = ocr_prep(enhanced)
    elif mode == "heavy":
        enhanced = enhance(raw, heavy=True)
    else:  # vision
        enhanced = enhance(raw, heavy=False)

    return enhanced, info


# ── 2. BLIP Visual Description ─────────────────────────

_processor = None
_model = None


def _load_blip():
    """Lazy-load BLIP model (first call downloads ~1GB)."""
    global _processor, _model
    if _model is not None:
        return
    print("Loading BLIP vision model...", flush=True, end=" ")
    try:
        _processor = BlipProcessor.from_pretrained(MODEL_ID, local_files_only=True)
        _model = BlipForConditionalGeneration.from_pretrained(MODEL_ID, local_files_only=True)
    except (OSError, ValueError):
        # Model not found locally — download from HuggingFace
        print("(first run, downloading ~1GB — please wait...)", flush=True)
        _processor = BlipProcessor.from_pretrained(MODEL_ID)
        _model = BlipForConditionalGeneration.from_pretrained(MODEL_ID)
    print("ready!", flush=True)


def describe(img: np.ndarray, detail: bool = False) -> str:
    """Run BLIP visual captioning on an enhanced image."""
    _load_blip()
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb)
    inputs = _processor(pil_img, return_tensors="pt")
    max_len = 150 if detail else 80
    out = _model.generate(**inputs, max_new_tokens=max_len)
    return _processor.decode(out[0], skip_special_tokens=True)


# ── 3. MinerU OCR ──────────────────────────────────────

def ocr_extract(image_path: str) -> str:
    """Extract text from image using MinerU flash-extract (free, no token)."""
    result = subprocess.run(
        ["mineru-open-api", "flash-extract", image_path],
        capture_output=True, text=True, timeout=120
    )
    if result.returncode != 0:
        return f"[MinerU error] {result.stderr.strip()}"
    return result.stdout.strip()


# ── 4. Deep Character Appearance Analysis ──────────────

def analyze_character(img: np.ndarray) -> dict:
    """Comprehensive character appearance analysis using pure OpenCV.

    Analyzes color palette, head/silhouette shape, eye/highlight detection,
    facial symmetry, and texture complexity — no AI model required.

    Returns a dict with:
      palette:       list of (percentage, color_name, rgb_tuple)
      main_color:    dominant color description
      head_shape:    round / oval / angular / mecha / irregular
      eyes:          detected eye-like features description
      symmetry:      front-facing / profile / angled
      texture:       smooth / detailed / complex
    """
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    result = {"size": f"{w}x{h}", "traits": []}

    # ── Color clustering ──
    pixels = img.reshape(-1, 3).astype(np.float32)
    sample = pixels[::max(1, len(pixels) // 2000)]

    k = 6
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 0.2)
    _, labels, centers = cv2.kmeans(sample, k, None, criteria, 5, cv2.KMEANS_PP_CENTERS)
    centers = centers.astype(int)

    unique, counts = np.unique(labels, return_counts=True)
    clusters = [(counts[i], centers[i]) for i in range(k)]
    clusters.sort(key=lambda x: -x[0])

    color_names = []
    for pct, bgr in clusters:
        pct_float = pct / len(labels)
        hsv = cv2.cvtColor(np.uint8([[bgr]]), cv2.COLOR_BGR2HSV)[0][0]
        h_val, s_val, v_val = hsv[0], hsv[1], hsv[2]

        # Human-friendly color naming
        if v_val < 50:
            name = "pure black"
        elif v_val < 100:
            if s_val < 30:
                name = "dark gray"
            elif h_val < 10 or h_val > 170:
                name = "dark red-brown"
            elif 35 <= h_val < 85:
                name = "dark green"
            elif 85 <= h_val < 125:
                name = "dark blue"
            else:
                name = "dark tone"
        elif v_val < 180:
            if s_val < 30:
                name = "light gray"
            elif h_val < 10 or h_val > 170:
                name = "red/red-brown"
            elif 10 <= h_val < 25:
                name = "orange"
            elif 25 <= h_val < 35:
                name = "yellow/gold"
            elif 35 <= h_val < 85:
                name = "green"
            elif 85 <= h_val < 125:
                name = "blue"
            elif 125 <= h_val < 150:
                name = "purple"
            else:
                name = "pink"
        else:
            if s_val < 20:
                name = "white/bright-white"
            elif h_val < 10 or h_val > 170:
                name = "bright red"
            elif 25 <= h_val < 35:
                name = "bright gold/yellow"
            elif 35 <= h_val < 85:
                name = "bright green/fluorescent-green"
            elif 85 <= h_val < 125:
                name = "bright blue/cyan"
            else:
                name = "bright tone"

        color_names.append((pct_float, name, (int(bgr[2]), int(bgr[1]), int(bgr[0]))))

    result["palette"] = color_names
    dominant = color_names[0]
    result["main_color"] = f"{dominant[1]} dominant ({dominant[0]*100:.0f}%)"

    # ── Silhouette & shape ──
    border_pixels = np.concatenate([
        img[0, :, :], img[-1, :, :], img[:, 0, :], img[:, -1, :]
    ], axis=0)
    bg_color = np.median(border_pixels, axis=0).astype(np.uint8)

    diff = np.abs(img.astype(int) - bg_color.astype(int)).max(axis=2)
    fg_mask = (diff > 30).astype(np.uint8) * 255

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, kernel)
    fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kernel)

    fg_ratio = (fg_mask > 0).sum() / fg_mask.size
    result["fg_ratio"] = f"{fg_ratio * 100:.0f}%"

    contours, _ = cv2.findContours(fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        main_contour = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(main_contour)
        perimeter = cv2.arcLength(main_contour, True)
        hull = cv2.convexHull(main_contour)

        if perimeter > 0:
            circularity = 4 * np.pi * area / (perimeter ** 2)
            if circularity > 0.7:
                result["head_shape"] = "Round — likely spherical head/helmet"
            elif circularity > 0.5:
                result["head_shape"] = "Slightly round — oval head"
            elif circularity > 0.3:
                result["head_shape"] = "Irregular — may have horns/spikes/decorations"
            else:
                result["head_shape"] = "Complex polygon — mecha/alien silhouette, angular"

        hull_area = cv2.contourArea(hull)
        if hull_area > 0:
            solidity = area / hull_area
            if solidity > 0.9:
                result["outline_smoothness"] = "Smooth, full silhouette"
            elif solidity > 0.7:
                result["outline_smoothness"] = "Concavities/protrusions (possible armor plating)"
            else:
                result["outline_smoothness"] = "Highly complex — multi-layer armor or alien structure"

        x, y, bw, bh = cv2.boundingRect(main_contour)
        aspect = bw / bh if bh > 0 else 1
        if aspect > 1.3:
            result["aspect"] = "Wider than tall"
        elif aspect < 0.75:
            result["aspect"] = "Taller than wide"
        else:
            result["aspect"] = "Balanced proportions"

    # ── Eye / highlight detection ──
    bright_mask = (gray > 200).astype(np.uint8) * 255
    bright_pct = (bright_mask > 0).sum() / bright_mask.size

    num_labels, labels_im, stats, centroids = cv2.connectedComponentsWithStats(
        bright_mask, connectivity=8
    )

    bright_regions = []
    for i in range(1, num_labels):
        if stats[i, cv2.CC_STAT_AREA] > 3:
            cx, cy = centroids[i]
            region_pixels = img[labels_im == i]
            avg_color = region_pixels.mean(axis=0) if len(region_pixels) > 0 else np.array([0, 0, 0])
            bright_regions.append({
                "cx": cx, "cy": cy,
                "w": int(stats[i, cv2.CC_STAT_WIDTH]),
                "h": int(stats[i, cv2.CC_STAT_HEIGHT]),
                "area": int(stats[i, cv2.CC_STAT_AREA]),
                "color_bgr": avg_color.astype(int),
            })

    if len(bright_regions) >= 2:
        bright_regions.sort(key=lambda r: -r["area"])
        top = bright_regions[:4]

        pairs = []
        for i in range(len(top)):
            for j in range(i + 1, len(top)):
                dy = abs(top[i]["cy"] - top[j]["cy"])
                dx = abs(top[i]["cx"] - top[j]["cx"])
                if dy < h * 0.15 and dx > w * 0.05 and dx < w * 0.6:
                    pairs.append((top[i], top[j], dx))

        if pairs:
            eye_pair = min(pairs, key=lambda p: p[2] if p[2] > w * 0.1 else float('inf'))
            e1, e2, edist = eye_pair
            hsv_eye = cv2.cvtColor(np.uint8([[e1["color_bgr"]]]), cv2.COLOR_BGR2HSV)[0][0]

            if hsv_eye[1] < 30:
                eye_color_name = "white/silver" if hsv_eye[2] > 200 else "gray-white"
            elif 35 <= hsv_eye[0] < 85:
                eye_color_name = "green"
            elif 85 <= hsv_eye[0] < 125:
                eye_color_name = "blue"
            elif hsv_eye[0] < 10 or hsv_eye[0] > 170:
                eye_color_name = "red"
            elif 25 <= hsv_eye[0] < 35:
                eye_color_name = "yellow/gold"
            else:
                eye_color_name = "bright"

            is_symmetric = "symmetric" if abs(e1["cy"] - e2["cy"]) < h * 0.05 else "slightly asymmetric"
            eyeline_ratio = ((e1["cy"] + e2["cy"]) / 2) / h

            result["eyes"] = (
                f"Detected a pair of {is_symmetric} bright spots "
                f"(distance {edist:.0f}px), {eye_color_name} colored, "
                f"at {eyeline_ratio * 100:.0f}% from top — likely eyes"
            )
        else:
            result["eyes"] = f"Detected {bright_pct * 100:.1f}% highlight area, but no symmetric eye pair"
    elif bright_pct > 0.01:
        result["eyes"] = f"Detected {bright_pct * 100:.1f}% highlight — possible single eye / monocle / glowing core"
    else:
        result["eyes"] = "No prominent eye-like highlights detected"

    # ── Symmetry (face orientation) ──
    left = gray[:, :w // 2]
    right = cv2.flip(gray[:, w // 2:], 1)
    min_w_ = min(left.shape[1], right.shape[1])
    left_crop = left[:, :min_w_]
    right_crop = right[:, :min_w_]
    mse = ((left_crop.astype(float) - right_crop.astype(float)) ** 2).mean()
    sym_score = max(0, 1 - mse / 5000)

    if sym_score > 0.85:
        result["symmetry"] = "Highly symmetric — front-facing, symmetrical design"
    elif sym_score > 0.6:
        result["symmetry"] = "Moderately symmetric — possibly front-facing with slight differences"
    elif sym_score > 0.35:
        result["symmetry"] = "Asymmetric — likely profile / 30-degree angle"
    else:
        result["symmetry"] = "Strongly asymmetric — side view / angled shot, or inherently asymmetrical design"

    # ── Texture complexity ──
    local_std_sq = cv2.blur(gray.astype(float) ** 2, (10, 10)) - cv2.blur(gray.astype(float), (10, 10)) ** 2
    local_std = np.sqrt(np.maximum(local_std_sq, 0))
    texture_score = local_std.mean()

    if texture_score > 30:
        result["texture"] = "Rich texture — dense details (complex mechanical/armor/hair)"
    elif texture_score > 15:
        result["texture"] = "Moderate texture — some detail but not intricate"
    else:
        result["texture"] = "Smooth texture — clean surfaces (smooth armor/skin/minimalist design)"

    # ── Trait labels ──
    seen = set()
    result["traits"] = []
    for pct, name, _ in color_names:
        if pct > 0.03 and name not in seen:
            result["traits"].append(name)
            seen.add(name)
    return result


def print_character_report(data: dict):
    """Pretty-print character appearance analysis report."""
    print(f"""
  ==================================
         Character Appearance
         Deep Analysis
  ==================================
  """)
    print(f"  Image size: {data['size']}")
    print(f"  Foreground: {data.get('fg_ratio', 'N/A')}")

    print(f"\n  -- Color Palette --")
    print(f"  Dominant: {data.get('main_color', 'N/A')}")
    print(f"  Full palette:")
    for pct, name, rgb in data.get("palette", []):
        bar = "#" * max(1, int(pct * 30))
        print(f"    {bar} {name} ({pct * 100:.1f}%)")

    print(f"\n  -- Silhouette --")
    for key in ["head_shape", "outline_smoothness", "aspect"]:
        if key in data:
            print(f"  {data[key]}")

    print(f"\n  -- Eyes / Highlights --")
    if "eyes" in data:
        print(f"  {data['eyes']}")

    print(f"\n  -- Face Orientation --")
    if "symmetry" in data:
        print(f"  {data['symmetry']}")

    print(f"\n  -- Texture --")
    if "texture" in data:
        print(f"  {data['texture']}")

    print(f"\n  -- Trait Tags --")
    print(f"  {', '.join(data.get('traits', []))}")
    print()


# ── Main ───────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="AgentVision — OpenCV + BLIP + MinerU image recognition pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    python vision.py photo.jpg                 # Enhance -> visual description
    python vision.py photo.jpg --character     # Character appearance deep analysis
    python vision.py photo.jpg --ocr           # OCR text extraction
    python vision.py photo.jpg --full          # Description + OCR
    python vision.py photo.jpg --info          # Quality analysis only
    python vision.py photo.jpg --enhance       # Heavy enhancement
    python vision.py photo.jpg --detail        # More detailed description
    python vision.py photo.jpg -o ./enhanced   # Save enhanced image
        """
    )
    parser.add_argument("images", nargs="+", help="Image file path(s)")
    parser.add_argument("--ocr", action="store_true", help="OCR text extraction (MinerU)")
    parser.add_argument("--full", action="store_true", help="Full pipeline: description + OCR")
    parser.add_argument("--enhance", action="store_true", help="Heavy enhancement (blurry/low-quality images)")
    parser.add_argument("--detail", action="store_true", help="More detailed visual description")
    parser.add_argument("--info", action="store_true", help="Image quality analysis only")
    parser.add_argument("--character", action="store_true", help="Deep character appearance analysis")
    parser.add_argument("--raw", action="store_true", help="Skip preprocessing, describe original")
    parser.add_argument("-o", "--output", help="Directory to save enhanced images", default=None)

    args = parser.parse_args()

    for path in args.images:
        if not os.path.exists(path):
            print(f"[X] File not found: {path}\n")
            continue

        basename = os.path.basename(path)

        # Determine preprocessing mode
        if args.raw:
            prep_mode = "none"
        elif args.enhance:
            prep_mode = "heavy"
        elif args.ocr and not args.full:
            prep_mode = "ocr"
        else:
            prep_mode = "vision"

        # Step 1: OpenCV preprocessing + quality analysis
        try:
            enhanced, quality = load_and_preprocess(path, mode=prep_mode)
        except Exception as e:
            print(f"[X] {basename}: {e}\n")
            continue

        print(f"--- {basename} ({quality['resolution']}) ---")
        print(f"  Blur: {quality['blur_level']} ({quality['blur_score']})")
        print(f"  Brightness: {quality['brightness_level']} ({quality['brightness']})")
        print(f"  Contrast: {quality['contrast_level']} ({quality['contrast']})")
        print(f"  Preprocessing: {prep_mode}")

        # Save enhanced image
        if args.output:
            os.makedirs(args.output, exist_ok=True)
            out_path = os.path.join(args.output, basename)
            _, ext = os.path.splitext(out_path)
            success, buf = cv2.imencode(ext, enhanced)
            if success:
                buf.tofile(out_path)
                print(f"  [SAVE] Enhanced image saved: {out_path}")

        if args.info:
            print()
            continue

        # Step 2: Character appearance deep analysis (uses RAW image for accurate colors)
        if args.character:
            raw_img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
            char_data = analyze_character(raw_img)
            print_character_report(char_data)
            print()
            continue

        # Step 3: BLIP visual description
        if not args.ocr or args.full:
            print(f"  [VISION] AI Description:")
            try:
                desc = describe(enhanced, detail=args.detail)
                print(f"     {desc}")
            except Exception as e:
                print(f"     [X] Description failed: {e}")

        # Step 4: MinerU OCR
        if args.ocr or args.full:
            print(f"  [OCR] MinerU Text Extraction:")
            tmp = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
            tmp_path = tmp.name
            tmp.close()  # Close before writing on Windows
            success, buf = cv2.imencode(".png", enhanced)
            if success:
                buf.tofile(tmp_path)
                try:
                    text = ocr_extract(tmp_path)
                    if text:
                        for line in text.split("\n"):
                            print(f"     {line}")
                    else:
                        print(f"     (No text detected)")
                except Exception as e:
                    print(f"     [X] OCR failed: {e}")
                finally:
                    try:
                        os.unlink(tmp_path)
                    except Exception:
                        pass
            else:
                print(f"     [X] Failed to write temp file")
                try:
                    os.unlink(tmp_path)
                except Exception:
                    pass

        print()
