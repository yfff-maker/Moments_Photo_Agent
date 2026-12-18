from dataclasses import dataclass
from datetime import datetime
import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageOps, ImageStat

try:
    import pillow_heif

    pillow_heif.register_heif_opener()
    HEIF_ENABLED = True
except Exception:
    HEIF_ENABLED = False


@dataclass
class PhotoFeatures:
    photo_id: str
    file_path: str
    width: int
    height: int
    taken_at: str  # ISO-8601 timestamp
    lab_l: float
    lab_a: float
    lab_b: float
    dominant_hex: str
    sharpness: float
    is_usable: bool
    reject_reason: str


def rgb_to_lab(r: float, g: float, b: float) -> tuple[float, float, float]:
    """Convert sRGB (0-255) to approximate CIELAB for perceptual color distance."""

    def _linearize(c: float) -> float:
        c = c / 255.0
        return ((c + 0.055) / 1.055) ** 2.4 if c > 0.04045 else c / 12.92

    rl, gl, bl = _linearize(r), _linearize(g), _linearize(b)
    x = (rl * 0.4124564 + gl * 0.3575761 + bl * 0.1804375) / 0.95047
    y = (rl * 0.2126729 + gl * 0.7151522 + bl * 0.0721750) / 1.00000
    z = (rl * 0.0193339 + gl * 0.1191920 + bl * 0.9503041) / 1.08883

    def _f(t: float) -> float:
        return t ** (1 / 3) if t > 0.008856 else (7.787 * t) + (16 / 116)

    fx, fy, fz = _f(x), _f(y), _f(z)
    l_val = (116 * fy) - 16
    a_val = 500 * (fx - fy)
    b_val = 200 * (fy - fz)
    return round(l_val, 2), round(a_val, 2), round(b_val, 2)


def lab_delta_e(
    lab1: tuple[float, float, float], lab2: tuple[float, float, float]
) -> float:
    """Euclidean CIE76 color difference ΔE between two LAB colors."""
    return round(
        math.sqrt(
            (lab1[0] - lab2[0]) ** 2
            + (lab1[1] - lab2[1]) ** 2
            + (lab1[2] - lab2[2]) ** 2
        ),
        2,
    )


def _extract_taken_at(img: Image.Image, path: Path) -> str:
    try:
        exif = img.getexif()
        # 36867 = DateTimeOriginal, 306 = DateTime
        raw = exif.get(36867) or exif.get(306)
        if raw:
            dt = datetime.strptime(str(raw), "%Y:%m:%d %H:%M:%S")
            return dt.isoformat()
    except Exception:
        pass
    return datetime.fromtimestamp(path.stat().st_mtime).isoformat()


def analyze_photo(path: Path) -> PhotoFeatures:
    """Extract resolution, EXIF timestamp, perceptual CIELAB dominant tone, and blur check."""
    with Image.open(path) as raw_img:
        taken_at = _extract_taken_at(raw_img, path)
        img = ImageOps.exif_transpose(raw_img)
        width, height = img.size
        rgb_img = img.convert("RGB")

        # Downscale for fast dominant color & edge-energy sharpness computation
        small = rgb_img.resize((96, 96))
        mean_rgb = ImageStat.Stat(small).mean
        r, g, b = mean_rgb[0], mean_rgb[1], mean_rgb[2]
        lab_l, lab_a, lab_b = rgb_to_lab(r, g, b)
        dominant_hex = f"#{int(r):02x}{int(g):02x}{int(b):02x}"

        gray = rgb_img.resize((256, 256)).convert("L")
        # Crop 2px border to avoid artificial boundary spikes from FIND_EDGES kernel
        edges = gray.filter(ImageFilter.FIND_EDGES).crop((2, 2, 254, 254))
        sharpness = round(ImageStat.Stat(edges).stddev[0], 2)

        is_usable = True
        reject_reason = ""
        if min(width, height) < 300:
            is_usable = False
            reject_reason = "resolution_too_low"
        elif sharpness < 3.0:
            is_usable = False
            reject_reason = "too_blurry"

        return PhotoFeatures(
            photo_id=path.name,
            file_path=str(path),
            width=width,
            height=height,
            taken_at=taken_at,
            lab_l=lab_l,
            lab_a=lab_a,
            lab_b=lab_b,
            dominant_hex=dominant_hex,
            sharpness=sharpness,
            is_usable=is_usable,
            reject_reason=reject_reason,
        )


def build_contact_sheet(
    photo_paths: list[Path],
    output_path: Path,
    *,
    tile_size: int = 256,
    cols: int = 4,
) -> Path:
    """Stitch candidate thumbnails into one numbered grid image to cut VLM token cost by 80%+."""
    if not photo_paths:
        raise ValueError("photo_paths cannot be empty")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    rows = math.ceil(len(photo_paths) / cols)
    canvas = Image.new("RGB", (cols * tile_size, rows * tile_size), color=(24, 24, 28))
    draw = ImageDraw.Draw(canvas)

    for idx, p in enumerate(photo_paths):
        row, col = divmod(idx, cols)
        x0, y0 = col * tile_size, row * tile_size
        with Image.open(p) as im:
            thumb = ImageOps.exif_transpose(im).convert("RGB")
            thumb.thumbnail((tile_size - 8, tile_size - 8))
            offset_x = x0 + (tile_size - thumb.width) // 2
            offset_y = y0 + (tile_size - thumb.height) // 2
            canvas.paste(thumb, (offset_x, offset_y))

        # High-contrast index badge (#1, #2, ...) for reliable VLM reference
        badge = f"#{idx + 1}"
        draw.rectangle([x0 + 6, y0 + 6, x0 + 54, y0 + 30], fill=(15, 23, 42))
        draw.text((x0 + 14, y0 + 12), badge, fill=(255, 255, 255))

    canvas.save(output_path, format="JPEG", quality=85)
    return output_path


def build_selection_context_strip(
    hero_path: Path,
    locked_paths: list[Path],
    output_path: Path,
    *,
    tile_size: int = 256,
) -> Path:
    """Stitch HERO + already-locked companion photos so VLM keeps visual continuity during refill rounds."""
    all_paths = [hero_path] + locked_paths
    cols = min(len(all_paths), 4)
    rows = math.ceil(len(all_paths) / cols)
    canvas = Image.new("RGB", (cols * tile_size, rows * tile_size), color=(24, 24, 28))
    draw = ImageDraw.Draw(canvas)

    for idx, p in enumerate(all_paths):
        row, col = divmod(idx, cols)
        x0, y0 = col * tile_size, row * tile_size
        with Image.open(p) as im:
            thumb = ImageOps.exif_transpose(im).convert("RGB")
            thumb.thumbnail((tile_size - 8, tile_size - 8))
            offset_x = x0 + (tile_size - thumb.width) // 2
            offset_y = y0 + (tile_size - thumb.height) // 2
            canvas.paste(thumb, (offset_x, offset_y))

        badge = "HERO" if idx == 0 else f"LOCKED {idx}"
        badge_w = 64 if idx == 0 else 86
        draw.rectangle([x0 + 6, y0 + 6, x0 + 6 + badge_w, y0 + 30], fill=(15, 23, 42))
        draw.text((x0 + 14, y0 + 12), badge, fill=(255, 255, 255))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path, format="JPEG", quality=85)
    return output_path


def _adj_for(path: Path, adjustments: dict[str, dict] | None) -> dict:
    if not adjustments:
        return {}
    return adjustments.get(path.name) or {}


def build_moments_grid(
    hero_path: Path,
    selected_paths: list[Path],
    output_path: Path,
    *,
    cell_size: int = 360,
    padding: int = 0,
    gap: int = 0,
    adjustments: dict[str, dict] | None = None,
) -> Path:
    """Render a seamless WeChat Moments-style square grid (hero photo + selected companions)."""
    all_paths = [hero_path] + selected_paths
    n = len(all_paths)
    cols = 2 if n <= 4 else 3
    rows = math.ceil(n / cols)

    width = cols * cell_size + max(0, cols - 1) * gap + padding * 2
    height = rows * cell_size + max(0, rows - 1) * gap + padding * 2
    canvas = Image.new("RGB", (width, height), color=(255, 255, 255))

    for idx, p in enumerate(all_paths):
        row, col = divmod(idx, cols)
        x0 = padding + col * (cell_size + gap)
        y0 = padding + row * (cell_size + gap)
        adj = _adj_for(p, adjustments)
        with Image.open(p) as im:
            sq = _center_crop_resize(
                im,
                cell_size,
                cell_size,
                rotate=int(adj.get("rotate", 0)),
                zoom=float(adj.get("zoom", 1.0)),
                offset_x=float(adj.get("offset_x", 0.0)),
                offset_y=float(adj.get("offset_y", 0.0)),
            )
            canvas.paste(sq, (x0, y0))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path, format="JPEG", quality=94)
    return output_path


def resolve_layout(layout: str, user_intent: str = "") -> str:
    """Resolve 'auto' layout from user intent keywords, otherwise honor explicit layout."""
    if layout in ("grid", "vertical_strip", "top_hero_bottom_two", "left_hero_right_two"):
        return layout
    if any(kw in user_intent for kw in ("上大下二", "上一下二", "主图在上")):
        return "top_hero_bottom_two"
    if any(kw in user_intent for kw in ("左大右二", "左一右二", "杂志拼图")):
        return "left_hero_right_two"
    vertical_keywords = ("竖拼", "竖排", "长图", "三格", "三宫格", "电影感", "胶片")
    if any(kw in user_intent for kw in vertical_keywords):
        return "vertical_strip"
    return "grid"


def _center_crop_resize(
    img: Image.Image,
    target_w: int,
    target_h: int,
    *,
    rotate: int = 0,
    zoom: float = 1.0,
    offset_x: float = 0.0,
    offset_y: float = 0.0,
) -> Image.Image:
    """EXIF-orient, optionally rotate/zoom/pan, cover-crop to target ratio without stretching, then resize."""
    rgb = ImageOps.exif_transpose(img).convert("RGB")
    rot = int(rotate) % 360
    if rot:
        # Negative angle in Pillow rotates clockwise, matching CSS rotate(deg)
        rgb = rgb.rotate(-rot, expand=True)

    src_ratio = rgb.width / rgb.height
    dst_ratio = target_w / target_h
    if src_ratio > dst_ratio:
        base_h = rgb.height
        base_w = rgb.height * dst_ratio
    else:
        base_w = rgb.width
        base_h = rgb.width / dst_ratio

    z = min(max(float(zoom), 1.0), 3.0)
    crop_w = max(1, int(round(base_w / z)))
    crop_h = max(1, int(round(base_h / z)))

    max_shift_x = max(0.0, (rgb.width - crop_w) / 2.0)
    max_shift_y = max(0.0, (rgb.height - crop_h) / 2.0)
    ox = min(max(float(offset_x), -1.0), 1.0)
    oy = min(max(float(offset_y), -1.0), 1.0)

    cx = rgb.width / 2.0 + ox * max_shift_x
    cy = rgb.height / 2.0 + oy * max_shift_y
    left = int(round(min(max(cx - crop_w / 2.0, 0.0), rgb.width - crop_w)))
    top = int(round(min(max(cy - crop_h / 2.0, 0.0), rgb.height - crop_h)))

    cropped = rgb.crop((left, top, left + crop_w, top + crop_h))
    return cropped.resize((target_w, target_h), Image.Resampling.LANCZOS)


def build_vertical_strip(
    hero_path: Path,
    selected_paths: list[Path],
    output_path: Path,
    *,
    frame_width: int = 1080,
    frame_height: int = 640,
    padding: int = 0,
    gap: int = 0,
    adjustments: dict[str, dict] | None = None,
) -> Path:
    """Render a seamless cinematic vertical photo strip (places hero in the middle for 3-frame strips)."""
    if len(selected_paths) == 2:
        # Classic 3-frame cinematic layout: scene -> hero portrait -> detail
        ordered_paths = [selected_paths[0], hero_path, selected_paths[1]]
    else:
        ordered_paths = [hero_path] + selected_paths

    n = len(ordered_paths)
    width = frame_width + padding * 2
    height = n * frame_height + max(0, n - 1) * gap + padding * 2
    canvas = Image.new("RGB", (width, height), color=(255, 255, 255))

    for idx, p in enumerate(ordered_paths):
        y0 = padding + idx * (frame_height + gap)
        adj = _adj_for(p, adjustments)
        with Image.open(p) as im:
            frame = _center_crop_resize(
                im,
                frame_width,
                frame_height,
                rotate=int(adj.get("rotate", 0)),
                zoom=float(adj.get("zoom", 1.0)),
                offset_x=float(adj.get("offset_x", 0.0)),
                offset_y=float(adj.get("offset_y", 0.0)),
            )
            canvas.paste(frame, (padding, y0))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path, format="JPEG", quality=94)
    return output_path


def build_top_hero_bottom_two(
    hero_path: Path,
    selected_paths: list[Path],
    output_path: Path,
    *,
    canvas_width: int = 1080,
    canvas_height: int = 1440,
    padding: int = 0,
    gap: int = 0,
    adjustments: dict[str, dict] | None = None,
) -> Path:
    """Render seamless 3:4 template: 1 large hero on top + 2 side-by-side companions below."""
    inner_w = canvas_width - padding * 2
    inner_h = canvas_height - padding * 2 - gap
    top_h = int(inner_h * 0.58)
    bot_h = inner_h - top_h
    bot_w = (inner_w - gap) // 2

    canvas = Image.new("RGB", (canvas_width, canvas_height), color=(255, 255, 255))
    h_adj = _adj_for(hero_path, adjustments)
    with Image.open(hero_path) as im:
        canvas.paste(
            _center_crop_resize(
                im,
                inner_w,
                top_h,
                rotate=int(h_adj.get("rotate", 0)),
                zoom=float(h_adj.get("zoom", 1.0)),
                offset_x=float(h_adj.get("offset_x", 0.0)),
                offset_y=float(h_adj.get("offset_y", 0.0)),
            ),
            (padding, padding),
        )

    companions = selected_paths[:2]
    if len(companions) == 1:
        companions = [companions[0], hero_path]
    elif len(companions) == 0:
        companions = [hero_path, hero_path]

    y_bot = padding + top_h + gap
    for idx, p in enumerate(companions):
        x_bot = padding + idx * (bot_w + gap)
        w = bot_w if idx == 0 else (inner_w - bot_w - gap)
        adj = _adj_for(p, adjustments)
        with Image.open(p) as im:
            canvas.paste(
                _center_crop_resize(
                    im,
                    w,
                    bot_h,
                    rotate=int(adj.get("rotate", 0)),
                    zoom=float(adj.get("zoom", 1.0)),
                    offset_x=float(adj.get("offset_x", 0.0)),
                    offset_y=float(adj.get("offset_y", 0.0)),
                ),
                (x_bot, y_bot),
            )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path, format="JPEG", quality=94)
    return output_path


def build_left_hero_right_two(
    hero_path: Path,
    selected_paths: list[Path],
    output_path: Path,
    *,
    canvas_width: int = 1440,
    canvas_height: int = 1080,
    padding: int = 0,
    gap: int = 0,
    adjustments: dict[str, dict] | None = None,
) -> Path:
    """Render seamless 4:3 template: 1 tall hero on left + 2 stacked companions on right."""
    inner_w = canvas_width - padding * 2 - gap
    inner_h = canvas_height - padding * 2
    left_w = int(inner_w * 0.55)
    right_w = inner_w - left_w
    right_h = (inner_h - gap) // 2

    canvas = Image.new("RGB", (canvas_width, canvas_height), color=(255, 255, 255))
    h_adj = _adj_for(hero_path, adjustments)
    with Image.open(hero_path) as im:
        canvas.paste(
            _center_crop_resize(
                im,
                left_w,
                inner_h,
                rotate=int(h_adj.get("rotate", 0)),
                zoom=float(h_adj.get("zoom", 1.0)),
                offset_x=float(h_adj.get("offset_x", 0.0)),
                offset_y=float(h_adj.get("offset_y", 0.0)),
            ),
            (padding, padding),
        )

    companions = selected_paths[:2]
    if len(companions) == 1:
        companions = [companions[0], hero_path]
    elif len(companions) == 0:
        companions = [hero_path, hero_path]

    x_right = padding + left_w + gap
    for idx, p in enumerate(companions):
        y_right = padding + idx * (right_h + gap)
        h = right_h if idx == 0 else (inner_h - right_h - gap)
        adj = _adj_for(p, adjustments)
        with Image.open(p) as im:
            canvas.paste(
                _center_crop_resize(
                    im,
                    right_w,
                    h,
                    rotate=int(adj.get("rotate", 0)),
                    zoom=float(adj.get("zoom", 1.0)),
                    offset_x=float(adj.get("offset_x", 0.0)),
                    offset_y=float(adj.get("offset_y", 0.0)),
                ),
                (x_right, y_right),
            )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path, format="JPEG", quality=94)
    return output_path
