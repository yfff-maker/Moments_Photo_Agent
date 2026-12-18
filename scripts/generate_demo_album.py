"""Generate a realistic 12-photo demo album with EXIF timestamps and varied tones."""

from datetime import datetime, timedelta
from pathlib import Path

from PIL import Image, ImageDraw


def _make_photo(
    path: Path,
    *,
    base_rgb: tuple[int, int, int],
    accent_rgb: tuple[int, int, int],
    label: str,
    taken_dt: datetime,
    blurry_flat: bool = False,
) -> None:
    width, height = 640, 640
    img = Image.new("RGB", (width, height), color=base_rgb)
    draw = ImageDraw.Draw(img)

    if not blurry_flat:
        # Draw geometric shapes/horizon to ensure realistic edge sharpness
        for i in range(0, height, 40):
            ratio = i / height
            color = tuple(
                int(base_rgb[c] * (1 - ratio * 0.25) + accent_rgb[c] * (ratio * 0.25))
                for c in range(3)
            )
            draw.rectangle([0, i, width, i + 40], fill=color)
        draw.ellipse([180, 140, 460, 420], outline=(255, 255, 255), width=6)
        draw.line([(40, 460), (600, 460)], fill=(255, 245, 230), width=5)
        draw.text((24, 24), label, fill=(255, 255, 255))

    exif = img.getexif()
    exif[36867] = taken_dt.strftime("%Y:%m:%d %H:%M:%S")  # DateTimeOriginal
    img.save(path, format="JPEG", quality=90, exif=exif.tobytes())


def generate_demo_album(target_dir: Path) -> list[Path]:
    target_dir.mkdir(parents=True, exist_ok=True)
    base_time = datetime(2026, 10, 1, 17, 45, 0)

    specs = [
        # 1. Hero portrait (warm golden sunset)
        ("hero_sunset_portrait.jpg", (215, 138, 92), (242, 186, 128), "HERO Sunset Portrait", timedelta(0), False),
        # 2-4. Same-day trip photos (only 3 usable warm photos -> forces relax_strategy when user asks for 5!)
        ("trip_01_sea_sunset.jpg", (210, 134, 88), (245, 178, 120), "Same-day Sea Sunset", timedelta(minutes=-25), False),
        ("trip_02_warm_coffee.jpg", (198, 126, 86), (232, 170, 118), "Same-day Coffee Detail", timedelta(hours=-2), False),
        ("trip_03_beach_walk.jpg", (222, 148, 102), (240, 190, 140), "Same-day Beach Walk", timedelta(minutes=18), False),
        # 5-6. Same-day cold/mismatched photos (should be rejected by color harmony)
        ("trip_04_noon_cold_sky.jpg", (72, 142, 224), (160, 210, 250), "Same-day Cold Noon", timedelta(hours=-5), False),
        ("trip_05_neon_blue_night.jpg", (32, 58, 140), (70, 120, 235), "Same-day Blue Neon", timedelta(hours=4), False),
        # 7-9. Historical warm aesthetic empty shots (10-18 days earlier -> recalled in relaxed_vibe)
        ("hist_01_autumn_leaves.jpg", (205, 130, 84), (235, 172, 110), "Hist Autumn Warmth", timedelta(days=-10), False),
        ("hist_02_amber_window.jpg", (218, 145, 96), (246, 192, 134), "Hist Amber Window", timedelta(days=-15), False),
        ("hist_03_golden_street.jpg", (202, 136, 95), (230, 176, 126), "Hist Golden Street", timedelta(days=-18), False),
        # 10. Older warm shot (60 days earlier -> recalled in cross_album)
        ("old_01_desert_dusk.jpg", (212, 140, 98), (238, 182, 130), "Old Desert Dusk", timedelta(days=-60), False),
        # 11. Green forest (mismatched hue)
        ("hist_04_green_forest.jpg", (48, 138, 72), (96, 178, 110), "Hist Green Forest", timedelta(days=-12), False),
        # 12. Blurry / flat rejected junk photo
        ("junk_01_blurry_pocket.jpg", (210, 135, 90), (210, 135, 90), "Blurry Junk", timedelta(minutes=5), True),
    ]

    created: list[Path] = []
    for name, base_rgb, accent_rgb, label, delta, blurry in specs:
        out = target_dir / name
        _make_photo(
            out,
            base_rgb=base_rgb,
            accent_rgb=accent_rgb,
            label=label,
            taken_dt=base_time + delta,
            blurry_flat=blurry,
        )
        created.append(out)
    return created


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent / "data" / "demo_album"
    files = generate_demo_album(root)
    print(f"Generated {len(files)} demo photos in {root}")
