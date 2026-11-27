"""Extract embedded PDF images and render pages that contain vector figures."""

import hashlib
import re
from pathlib import Path
from typing import Any, Dict, Optional, Union

import pymupdf as fitz
from PIL import Image

PdfPath = Union[str, Path]


def extract_charts(
    pdf_path: PdfPath,
    output_dir: Optional[PdfPath] = None,
    render_scale: float = 1.5,
) -> Dict[str, Any]:
    """Save embedded images and vector-art pages as image files.

    Rendered pages are page snapshots, not chart digitizations; plotted data
    points are not recovered by this function.
    """
    path = Path(pdf_path)
    if not path.is_file():
        raise FileNotFoundError("PDF not found: {}".format(path))
    destination = Path(output_dir) if output_dir else (
        Path(__file__).parent / "output" / "charts"
    )
    result: Dict[str, Any] = {
        "status": "success",
        "figures": [],
        "errors": [],
        "warnings": [],
    }

    try:
        destination.mkdir(parents=True, exist_ok=True)
    except OSError as error:
        return {
            "status": "error",
            "figures": [],
            "errors": [{"stage": "create_output_directory", "message": str(error)}],
            "warnings": [],
        }

    seen_hashes: Dict[str, Dict[str, Any]] = {}
    try:
        document = fitz.open(path)
    except Exception as error:
        return {
            "status": "error",
            "figures": [],
            "errors": [{"stage": "pdf_open", "message": str(error)}],
            "warnings": [],
        }

    with document:
        for page_number, page in enumerate(document, start=1):
            try:
                page_images = page.get_images(full=True)
            except Exception as error:
                result["errors"].append({
                    "stage": "image_listing",
                    "page": page_number,
                    "message": str(error),
                })
                continue
            page_has_embedded_image = bool(page_images)

            for image_number, image_info in enumerate(page_images, start=1):
                xref = image_info[0]
                try:
                    extracted = document.extract_image(xref)
                    image_bytes = extracted["image"]
                    digest = hashlib.sha256(image_bytes).hexdigest()
                    existing = seen_hashes.get(digest)
                    if existing:
                        if page_number not in existing["pages"]:
                            existing["pages"].append(page_number)
                        continue

                    image_format = re.sub(
                        r"[^a-zA-Z0-9]", "", extracted.get("ext", "png")
                    ).lower() or "png"
                    filename = "page_{:03d}_image_{:03d}.{}".format(
                        page_number, image_number, image_format
                    )
                    image_path = destination / filename
                    image_path.write_bytes(image_bytes)
                    try:
                        with Image.open(image_path) as image:
                            width, height = image.size
                    except (OSError, ValueError):
                        width = extracted.get("width")
                        height = extracted.get("height")

                    figure = {
                        "page": page_number,
                        "pages": [page_number],
                        "filename": filename,
                        "path": str(image_path),
                        "width": width,
                        "height": height,
                        "source": "embedded_image",
                        "xref": xref,
                    }
                    result["figures"].append(figure)
                    seen_hashes[digest] = figure
                except Exception as error:
                    result["errors"].append({
                        "stage": "image_extraction",
                        "page": page_number,
                        "xref": xref,
                        "message": str(error),
                    })

            if not page_has_embedded_image:
                try:
                    if page.get_drawings():
                        pixmap = page.get_pixmap(
                            matrix=fitz.Matrix(render_scale, render_scale),
                            alpha=False,
                        )
                        image_bytes = pixmap.tobytes("png")
                        digest = hashlib.sha256(image_bytes).hexdigest()
                        if digest not in seen_hashes:
                            filename = "page_{:03d}_rendered.png".format(page_number)
                            image_path = destination / filename
                            image_path.write_bytes(image_bytes)
                            figure = {
                                "page": page_number,
                                "pages": [page_number],
                                "filename": filename,
                                "path": str(image_path),
                                "width": pixmap.width,
                                "height": pixmap.height,
                                "source": "rendered_page",
                            }
                            result["figures"].append(figure)
                            seen_hashes[digest] = figure
                except Exception as error:
                    result["errors"].append({
                        "stage": "vector_rendering",
                        "page": page_number,
                        "message": str(error),
                    })

    if result["errors"]:
        result["status"] = "partial" if result["figures"] else "error"
    if not result["figures"]:
        result["warnings"].append(
            "No embedded images or renderable vector figures were found."
        )
    return result


def extract_figures(
    pdf_path: PdfPath,
    output_dir: Optional[PdfPath] = None,
    render_scale: float = 1.5,
) -> Dict[str, Any]:
    """Alias with a figure-focused name for integrators."""
    return extract_charts(pdf_path, output_dir, render_scale)