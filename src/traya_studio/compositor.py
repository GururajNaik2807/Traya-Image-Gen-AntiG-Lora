"""Modular infographic typography/layout compositor and genuine product photo compositor."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from PIL import Image, ImageDraw, ImageFilter, ImageFont

SUPPORTED_INFOGRAPHIC_LAYOUTS = (
    "top_hero_callouts",
    "step_cycle",
    "clean_sidebar",
    "split_vertical",
)


class LayoutOverflowError(ValueError):
    """Raised when infographic text or elements exceed safe layout bounds."""


@dataclass(frozen=True)
class InfographicTheme:
    """Visual palette and typography settings for Traya minimal infographics."""

    background_rgb: Tuple[int, int, int] = (250, 248, 244)
    heading_rgb: Tuple[int, int, int] = (34, 48, 40)
    body_rgb: Tuple[int, int, int] = (74, 86, 78)
    accent_rgb: Tuple[int, int, int] = (92, 122, 98)
    muted_line_rgb: Tuple[int, int, int] = (196, 192, 182)
    callout_bg_rgb: Tuple[int, int, int] = (242, 239, 231)
    footer_rgb: Tuple[int, int, int] = (118, 124, 118)
    margin_ratio: float = 0.06


def load_font(size: int, bold: bool = False, custom_font_path: Optional[Path] = None) -> ImageFont.ImageFont:
    """Load a scalable TrueType font across Windows and Linux/Kaggle with safe fallback."""
    candidates: List[Path] = []
    if custom_font_path is not None:
        candidates.append(custom_font_path)

    if bold:
        candidates.extend(
            [
                Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
                Path("/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"),
                Path("C:/Windows/Fonts/segoeuib.ttf"),
                Path("C:/Windows/Fonts/arialbd.ttf"),
            ]
        )
    else:
        candidates.extend(
            [
                Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
                Path("/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"),
                Path("C:/Windows/Fonts/segoeui.ttf"),
                Path("C:/Windows/Fonts/arial.ttf"),
            ]
        )

    for candidate in candidates:
        if candidate.exists():
            try:
                return ImageFont.truetype(str(candidate), size=size)
            except OSError:
                continue

    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def wrap_text_to_width(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.ImageFont,
    max_width_px: int,
) -> List[str]:
    """Word-wrap text so every line fits inside `max_width_px`."""
    words = text.split()
    if not words:
        return []

    lines: List[str] = []
    current = words[0]
    for word in words[1:]:
        trial = f"{current} {word}"
        bbox = draw.textbbox((0, 0), trial, font=font)
        if (bbox[2] - bbox[0]) <= max_width_px:
            current = trial
        else:
            lines.append(current)
            current = word
    lines.append(current)
    return lines


def _measure_lines(
    draw: ImageDraw.ImageDraw,
    lines: Sequence[str],
    font: ImageFont.ImageFont,
    line_spacing: int,
) -> Tuple[int, int]:
    if not lines:
        return (0, 0)
    joined = "\n".join(lines)
    bbox = draw.multiline_textbbox((0, 0), joined, font=font, spacing=line_spacing)
    return (bbox[2] - bbox[0], bbox[3] - bbox[1])


def _draw_text_checked(
    draw: ImageDraw.ImageDraw,
    pos: Tuple[int, int],
    lines: Sequence[str],
    font: ImageFont.ImageFont,
    fill: Tuple[int, int, int],
    box_bounds: Tuple[int, int, int, int],
    line_spacing: int = 8,
    label_name: str = "text",
) -> int:
    """Draw wrapped lines and enforce strict bounding-box overflow validation."""
    if not lines:
        return pos[1]
    text_w, text_h = _measure_lines(draw, lines, font, line_spacing)
    min_x, min_y, max_x, max_y = box_bounds
    if pos[0] < min_x or pos[1] < min_y or (pos[0] + text_w) > max_x or (pos[1] + text_h) > max_y:
        raise LayoutOverflowError(
            f"Infographic element '{label_name}' overflows layout bounds "
            f"(text={text_w}x{text_h} at {pos}, box={box_bounds})."
        )
    draw.multiline_text(pos, "\n".join(lines), font=font, fill=fill, spacing=line_spacing)
    return pos[1] + text_h


def _place_diagram_fit(
    canvas: Image.Image,
    diagram: Image.Image,
    box: Tuple[int, int, int, int],
) -> Tuple[int, int, int, int]:
    """Fit diagram cleanly inside `box` preserving aspect ratio without cropping."""
    bx0, by0, bx1, by1 = box
    box_w = max(1, bx1 - bx0)
    box_h = max(1, by1 - by0)
    src_w, src_h = diagram.size
    scale = min(box_w / src_w, box_h / src_h)
    fit_w = max(1, int(src_w * scale))
    fit_h = max(1, int(src_h * scale))
    resized = diagram.convert("RGB").resize((fit_w, fit_h), Image.Resampling.LANCZOS)
    dx = bx0 + (box_w - fit_w) // 2
    dy = by0 + (box_h - fit_h) // 2
    canvas.paste(resized, (dx, dy))
    return (dx, dy, dx + fit_w, dy + fit_h)


def _place_logo(
    canvas: Image.Image,
    logo_path: Path,
    top_right_box: Tuple[int, int, int, int],
) -> None:
    if not logo_path.exists():
        raise FileNotFoundError(f"Brand logo file not found: {logo_path}")
    with Image.open(logo_path) as raw_logo:
        logo = raw_logo.convert("RGBA")
        bx0, by0, bx1, by1 = top_right_box
        max_w = max(1, bx1 - bx0)
        max_h = max(1, by1 - by0)
        logo.thumbnail((max_w, max_h), Image.Resampling.LANCZOS)
        lx = bx1 - logo.width
        ly = by0
        canvas.paste(logo, (lx, ly), mask=logo)


class InfographicCompositor:
    """Renders exact programmatic text, callouts, arrows, and brand logo onto a clean diagram."""

    def __init__(
        self,
        theme: Optional[InfographicTheme] = None,
        font_regular_path: Optional[Path] = None,
        font_bold_path: Optional[Path] = None,
    ) -> None:
        self.theme = theme or InfographicTheme()
        self.font_regular_path = font_regular_path
        self.font_bold_path = font_bold_path

    def compose(
        self,
        diagram_image: Image.Image,
        text_spec: Dict[str, Any],
        target_size: Tuple[int, int] = (1080, 1440),
        logo_path: Optional[Path] = None,
    ) -> Image.Image:
        """Compose an infographic with strict bounds checks and generous whitespace."""
        width, height = target_size
        layout_name = str(text_spec.get("layout_name", "top_hero_callouts"))
        if layout_name not in SUPPORTED_INFOGRAPHIC_LAYOUTS:
            raise LayoutOverflowError(
                f"Unsupported infographic layout '{layout_name}'. "
                f"Expected one of {SUPPORTED_INFOGRAPHIC_LAYOUTS}."
            )

        canvas = Image.new("RGB", (width, height), self.theme.background_rgb)
        draw = ImageDraw.Draw(canvas)
        margin_x = int(width * self.theme.margin_ratio)
        margin_y = int(height * 0.045)

        font_section = load_font(max(18, int(width * 0.019)), bold=True, custom_font_path=self.font_bold_path)
        font_heading = load_font(max(34, int(width * 0.042)), bold=True, custom_font_path=self.font_bold_path)
        font_sub = load_font(max(20, int(width * 0.023)), bold=False, custom_font_path=self.font_regular_path)
        font_callout = load_font(max(18, int(width * 0.020)), bold=True, custom_font_path=self.font_bold_path)
        font_footer = load_font(max(15, int(width * 0.016)), bold=False, custom_font_path=self.font_regular_path)

        # Optional brand logo in upper-right safe header slot
        header_right_reserve = 0
        if logo_path is not None:
            logo_box = (width - margin_x - int(width * 0.18), margin_y, width - margin_x, margin_y + int(height * 0.06))
            _place_logo(canvas, logo_path, logo_box)
            header_right_reserve = int(width * 0.21)

        header_max_w = (width - 2 * margin_x) - header_right_reserve
        cursor_y = margin_y

        section_label = str(text_spec.get("section_label", "")).strip()
        if section_label:
            sec_lines = wrap_text_to_width(draw, section_label.upper(), font_section, header_max_w)
            cursor_y = _draw_text_checked(
                draw,
                (margin_x, cursor_y),
                sec_lines,
                font_section,
                self.theme.accent_rgb,
                (margin_x, margin_y, margin_x + header_max_w, int(height * 0.24)),
                line_spacing=4,
                label_name="section_label",
            )
            cursor_y += int(height * 0.01)

        heading = str(text_spec.get("heading", "")).strip()
        if heading:
            head_lines = wrap_text_to_width(draw, heading, font_heading, header_max_w)
            cursor_y = _draw_text_checked(
                draw,
                (margin_x, cursor_y),
                head_lines,
                font_heading,
                self.theme.heading_rgb,
                (margin_x, margin_y, margin_x + header_max_w, int(height * 0.24)),
                line_spacing=6,
                label_name="heading",
            )
            cursor_y += int(height * 0.012)

        subheading = str(text_spec.get("subheading", "")).strip()
        if subheading:
            sub_lines = wrap_text_to_width(draw, subheading, font_sub, width - 2 * margin_x)
            cursor_y = _draw_text_checked(
                draw,
                (margin_x, cursor_y),
                sub_lines,
                font_sub,
                self.theme.body_rgb,
                (margin_x, margin_y, width - margin_x, int(height * 0.28)),
                line_spacing=6,
                label_name="subheading",
            )
            cursor_y += int(height * 0.018)

        # Thin horizontal divider rule
        rule_y = max(cursor_y, int(height * 0.21))
        draw.line([(margin_x, rule_y), (width - margin_x, rule_y)], fill=self.theme.muted_line_rgb, width=2)

        footer_top = int(height * 0.925)
        content_top = rule_y + int(height * 0.025)
        content_bottom = footer_top - int(height * 0.025)

        callouts = list(text_spec.get("callouts", []))

        if layout_name in ("clean_sidebar", "split_vertical"):
            sidebar_w = int((width - 2 * margin_x) * 0.36)
            diag_box = (
                margin_x + sidebar_w + int(width * 0.03),
                content_top,
                width - margin_x,
                content_bottom,
            )
            placed_diag = _place_diagram_fit(canvas, diagram_image, diag_box)
            self._render_sidebar_callouts(
                draw,
                callouts,
                sidebar_box=(margin_x, content_top + 20, margin_x + sidebar_w, content_bottom),
                diag_box=placed_diag,
                font=font_callout,
            )
        elif layout_name == "step_cycle":
            diag_bottom = content_top + int((content_bottom - content_top) * 0.66)
            placed_diag = _place_diagram_fit(
                canvas,
                diagram_image,
                (margin_x, content_top, width - margin_x, diag_bottom),
            )
            self._render_bottom_row_callouts(
                draw,
                callouts,
                row_box=(margin_x, diag_bottom + 24, width - margin_x, content_bottom),
                diag_box=placed_diag,
                font=font_callout,
            )
        else:
            # top_hero_callouts
            placed_diag = _place_diagram_fit(
                canvas,
                diagram_image,
                (margin_x, content_top, width - margin_x, content_bottom),
            )
            self._render_overlay_callouts(
                draw,
                callouts,
                canvas_size=(width, height),
                margin_x=margin_x,
                diag_box=placed_diag,
                content_bounds=(margin_x, content_top, width - margin_x, content_bottom),
                font=font_callout,
            )

        footer_text = str(text_spec.get("footer", "")).strip()
        if footer_text:
            draw.line(
                [(margin_x, footer_top - 12), (width - margin_x, footer_top - 12)],
                fill=self.theme.muted_line_rgb,
                width=1,
            )
            f_lines = wrap_text_to_width(draw, footer_text, font_footer, width - 2 * margin_x)
            _draw_text_checked(
                draw,
                (margin_x, footer_top),
                f_lines,
                font_footer,
                self.theme.footer_rgb,
                (margin_x, footer_top, width - margin_x, height - int(height * 0.02)),
                line_spacing=4,
                label_name="footer",
            )

        return canvas

    def _render_sidebar_callouts(
        self,
        draw: ImageDraw.ImageDraw,
        callouts: Sequence[Dict[str, Any]],
        sidebar_box: Tuple[int, int, int, int],
        diag_box: Tuple[int, int, int, int],
        font: ImageFont.ImageFont,
    ) -> None:
        if not callouts:
            return
        sx0, sy0, sx1, sy1 = sidebar_box
        card_w = sx1 - sx0
        slot_h = max(60, (sy1 - sy0) // max(1, len(callouts)))
        dx0, dy0, dx1, dy1 = diag_box

        for idx, item in enumerate(callouts):
            label = str(item.get("label", "")).strip()
            if not label:
                continue
            cy = sy0 + idx * slot_h
            lines = wrap_text_to_width(draw, label, font, card_w - 28)
            tw, th = _measure_lines(draw, lines, font, 5)
            pad_y = 14
            box_bottom = cy + th + 2 * pad_y
            if box_bottom > sy1:
                raise LayoutOverflowError(f"Sidebar callout '{label}' overflows vertical bounds.")

            draw.rounded_rectangle(
                [sx0, cy, sx0 + card_w, box_bottom],
                radius=10,
                fill=self.theme.callout_bg_rgb,
                outline=self.theme.muted_line_rgb,
                width=2,
            )
            _draw_text_checked(
                draw,
                (sx0 + 14, cy + pad_y),
                lines,
                font,
                self.theme.heading_rgb,
                (sx0 + 10, cy + 6, sx0 + card_w - 10, box_bottom - 6),
                line_spacing=5,
                label_name=f"callout_{idx}",
            )

            anchor = item.get("anchor")
            if anchor and len(anchor) == 2:
                ax = int(dx0 + float(anchor[0]) * (dx1 - dx0))
                ay = int(dy0 + float(anchor[1]) * (dy1 - dy0))
                line_start = (sx0 + card_w, (cy + box_bottom) // 2)
                draw.line([line_start, (ax, ay)], fill=self.theme.accent_rgb, width=3)
                draw.ellipse([ax - 6, ay - 6, ax + 6, ay + 6], fill=self.theme.accent_rgb)

    def _render_bottom_row_callouts(
        self,
        draw: ImageDraw.ImageDraw,
        callouts: Sequence[Dict[str, Any]],
        row_box: Tuple[int, int, int, int],
        diag_box: Tuple[int, int, int, int],
        font: ImageFont.ImageFont,
    ) -> None:
        if not callouts:
            return
        rx0, ry0, rx1, ry1 = row_box
        count = len(callouts)
        gap = 18
        col_w = max(80, (rx1 - rx0 - gap * (count - 1)) // count)
        dx0, dy0, dx1, dy1 = diag_box

        for idx, item in enumerate(callouts):
            label = str(item.get("label", "")).strip()
            if not label:
                continue
            cx0 = rx0 + idx * (col_w + gap)
            lines = wrap_text_to_width(draw, label, font, col_w - 24)
            _, th = _measure_lines(draw, lines, font, 5)
            card_h = th + 28
            if ry0 + card_h > ry1:
                raise LayoutOverflowError(f"Step callout '{label}' overflows bottom row bounds.")

            draw.rounded_rectangle(
                [cx0, ry0, cx0 + col_w, ry0 + card_h],
                radius=10,
                fill=self.theme.callout_bg_rgb,
                outline=self.theme.muted_line_rgb,
                width=2,
            )
            _draw_text_checked(
                draw,
                (cx0 + 12, ry0 + 14),
                lines,
                font,
                self.theme.heading_rgb,
                (cx0 + 8, ry0 + 6, cx0 + col_w - 8, ry0 + card_h - 6),
                line_spacing=5,
                label_name=f"step_callout_{idx}",
            )

            anchor = item.get("anchor")
            if anchor and len(anchor) == 2:
                ax = int(dx0 + float(anchor[0]) * (dx1 - dx0))
                ay = int(dy0 + float(anchor[1]) * (dy1 - dy0))
                draw.line([(cx0 + col_w // 2, ry0), (ax, ay)], fill=self.theme.accent_rgb, width=3)
                draw.ellipse([ax - 6, ay - 6, ax + 6, ay + 6], fill=self.theme.accent_rgb)

    def _render_overlay_callouts(
        self,
        draw: ImageDraw.ImageDraw,
        callouts: Sequence[Dict[str, Any]],
        canvas_size: Tuple[int, int],
        margin_x: int,
        diag_box: Tuple[int, int, int, int],
        content_bounds: Tuple[int, int, int, int],
        font: ImageFont.ImageFont,
    ) -> None:
        width, height = canvas_size
        dx0, dy0, dx1, dy1 = diag_box
        max_pill_w = int((width - 2 * margin_x) * 0.34)

        for idx, item in enumerate(callouts):
            label = str(item.get("label", "")).strip()
            if not label:
                continue
            text_pos = item.get("text_pos", [0.08, 0.34 + idx * 0.2])
            px = max(margin_x, min(width - margin_x - max_pill_w, int(float(text_pos[0]) * width)))
            py = max(content_bounds[1], min(content_bounds[3] - 80, int(float(text_pos[1]) * height)))

            lines = wrap_text_to_width(draw, label, font, max_pill_w - 24)
            tw, th = _measure_lines(draw, lines, font, 4)
            pill_w = tw + 24
            pill_h = th + 20

            draw.rounded_rectangle(
                [px, py, px + pill_w, py + pill_h],
                radius=10,
                fill=self.theme.callout_bg_rgb,
                outline=self.theme.accent_rgb,
                width=2,
            )
            _draw_text_checked(
                draw,
                (px + 12, py + 10),
                lines,
                font,
                self.theme.heading_rgb,
                content_bounds,
                line_spacing=4,
                label_name=f"overlay_callout_{idx}",
            )

            anchor = item.get("anchor")
            if anchor and len(anchor) == 2:
                ax = int(dx0 + float(anchor[0]) * (dx1 - dx0))
                ay = int(dy0 + float(anchor[1]) * (dy1 - dy0))
                edge_x = px + pill_w if ax > (px + pill_w // 2) else px
                edge_y = py + pill_h // 2
                draw.line([(edge_x, edge_y), (ax, ay)], fill=self.theme.accent_rgb, width=3)
                draw.ellipse([ax - 6, ay - 6, ax + 6, ay + 6], fill=self.theme.accent_rgb)


def composite_product_photo(
    background_banner: Image.Image,
    product_cutout_path: Path,
    anchor_x_ratio: float = 0.72,
    anchor_bottom_ratio: float = 0.88,
    max_height_ratio: float = 0.62,
    shadow_opacity: int = 95,
) -> Image.Image:
    """Composite a genuine transparent-background product PNG into a generated banner scene."""
    if not product_cutout_path.exists():
        raise FileNotFoundError(f"Product cutout image not found: {product_cutout_path}")

    base = background_banner.convert("RGBA")
    bw, bh = base.size

    with Image.open(product_cutout_path) as raw_prod:
        product = raw_prod.convert("RGBA")

    # Trim fully transparent padding around product cutout
    alpha_bbox = product.getbbox()
    if alpha_bbox:
        product = product.crop(alpha_bbox)

    target_h = max(32, int(bh * max_height_ratio))
    scale = target_h / max(1, product.height)
    target_w = max(32, int(product.width * scale))
    product = product.resize((target_w, target_h), Image.Resampling.LANCZOS)

    paste_x = int(bw * anchor_x_ratio - target_w / 2)
    paste_y = int(bh * anchor_bottom_ratio - target_h)
    paste_x = max(16, min(bw - target_w - 16, paste_x))
    paste_y = max(16, min(bh - target_h - 16, paste_y))

    # Subtle contact ellipse shadow beneath product base
    shadow_layer = Image.new("RGBA", (bw, bh), (0, 0, 0, 0))
    shadow_draw = ImageDraw.Draw(shadow_layer)
    sh_y0 = min(bh - 12, paste_y + target_h - int(target_h * 0.04))
    sh_y1 = min(bh - 4, paste_y + target_h + int(target_h * 0.05))
    shadow_draw.ellipse(
        [paste_x + int(target_w * 0.08), sh_y0, paste_x + int(target_w * 0.92), sh_y1],
        fill=(20, 18, 16, shadow_opacity),
    )
    shadow_layer = shadow_layer.filter(ImageFilter.GaussianBlur(radius=14))

    composed = Image.alpha_composite(base, shadow_layer)
    composed.paste(product, (paste_x, paste_y), mask=product)
    return composed.convert("RGB")
