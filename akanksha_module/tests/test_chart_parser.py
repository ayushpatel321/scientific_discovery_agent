from pathlib import Path

import pymupdf as fitz
from PIL import Image

from akanksha_module.chart_parser import extract_charts


def test_extracts_embedded_image_once_with_page_metadata(tmp_path):
    image_path = tmp_path / "figure.png"
    Image.new("RGB", (40, 30), "white").save(image_path)
    pdf_path = tmp_path / "figures.pdf"
    document = fitz.open()
    page = document.new_page()
    page.insert_image(fitz.Rect(30, 30, 100, 100), filename=str(image_path))
    page = document.new_page()
    page.insert_image(fitz.Rect(30, 30, 100, 100), filename=str(image_path))
    document.save(pdf_path)
    document.close()

    result = extract_charts(pdf_path, tmp_path / "charts")

    assert result["status"] == "success"
    assert len(result["figures"]) == 1
    figure = result["figures"][0]
    assert figure["page"] == 1
    assert figure["pages"] == [1, 2]
    assert Path(figure["path"]).is_file()
    assert figure["width"] == 40
    assert figure["height"] == 30


def test_renders_vector_page_when_no_embedded_image_exists(tmp_path):
    pdf_path = tmp_path / "vector.pdf"
    document = fitz.open()
    page = document.new_page()
    page.draw_rect(fitz.Rect(40, 40, 180, 130), color=(1, 0, 0))
    document.save(pdf_path)
    document.close()

    result = extract_charts(pdf_path, tmp_path / "charts")

    assert result["figures"]
    assert result["figures"][0]["source"] == "rendered_page"
    assert Path(result["figures"][0]["path"]).is_file()
