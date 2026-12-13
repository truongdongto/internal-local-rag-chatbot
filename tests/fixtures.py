"""Generate small sample documents (Vietnamese content) for integration tests."""

from pathlib import Path
import csv
import os

from PIL import Image, ImageDraw, ImageFont

FONT_CANDIDATES = [
    "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/Library/Fonts/Arial Unicode.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
]

LEAVE_TABLE = [
    ["Thâm niên", "Số ngày phép"],
    ["Dưới 5 năm", "12"],
    ["Từ 5 đến 10 năm", "14"],
    ["Trên 10 năm", "16"],
]

IMAGE_LINES = ["MẪU ĐƠN XIN NGHỈ PHÉP", "Gửi trưởng phòng trước 3 ngày", "Mã biểu mẫu: HR-07"]

SCAN_LINES = [
    "QUY ĐỊNH VỀ CÔNG TÁC PHÍ",
    "Nhân viên đi công tác được hỗ trợ",
    "phụ cấp lưu trú 500.000 đồng mỗi ngày.",
    "Chi phí khách sạn thanh toán theo hóa đơn.",
]


def _font(size: int):
    for path in FONT_CANDIDATES:
        if os.path.exists(path):
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def text_image(lines, size=(1000, 360), font_size=44) -> Image.Image:
    img = Image.new("RGB", size, "white")
    draw = ImageDraw.Draw(img)
    font = _font(font_size)
    y = 40
    for line in lines:
        draw.text((40, y), line, fill="black", font=font)
        y += int(font_size * 1.6)
    return img


def make_docx(path: Path) -> Path:
    from docx import Document
    from docx.shared import Inches

    doc = Document()
    doc.add_heading("Sổ tay nhân viên", 0)
    doc.add_heading("Chính sách nghỉ phép", 1)
    doc.add_paragraph("Nhân viên chính thức được nghỉ phép năm có hưởng lương theo thâm niên như bảng dưới đây.")
    table = doc.add_table(rows=len(LEAVE_TABLE), cols=2)
    for r, row in enumerate(LEAVE_TABLE):
        for c, value in enumerate(row):
            table.cell(r, c).text = value
    doc.add_heading("Quy trình xin nghỉ", 1)
    doc.add_paragraph("Nhân viên điền mẫu đơn theo hình minh họa sau.")
    img_path = path.with_suffix(".png")
    text_image(IMAGE_LINES).save(img_path)
    doc.add_picture(str(img_path), width=Inches(5))
    img_path.unlink()
    doc.save(path)
    return path


def make_scanned_pdf(path: Path) -> Path:
    """Image-only PDF (no text layer), like a scanner output."""
    page = text_image(SCAN_LINES, size=(1240, 1754), font_size=48)
    page.save(path, "PDF", resolution=150)
    return path


def make_html(path: Path) -> Path:
    path.write_text(
        """<!doctype html><html><head><meta charset="utf-8"><title>Chính sách làm việc từ xa</title></head>
<body>
<nav><a href="/">Trang chủ</a> | <a href="/news">Tin tức</a> | <a href="/contact">Liên hệ</a></nav>
<main><article>
<h1>Chính sách làm việc từ xa</h1>
<p>Nhân viên được làm việc từ xa tối đa hai ngày mỗi tuần sau khi hoàn thành thời gian thử việc.
Đăng ký lịch làm việc từ xa với quản lý trực tiếp trước ngày thứ Sáu của tuần trước đó.</p>
<h2>Thiết bị hỗ trợ</h2>
<p>Công ty cấp máy tính xách tay và hỗ trợ chi phí internet hằng tháng theo bảng sau.</p>
<table><tr><th>Cấp bậc</th><th>Hỗ trợ internet</th></tr>
<tr><td>Nhân viên</td><td>200.000 đồng</td></tr><tr><td>Quản lý</td><td>300.000 đồng</td></tr></table>
</article></main>
<footer>© 2026 Công ty ABC. Mọi quyền được bảo lưu. Theo dõi chúng tôi trên mạng xã hội.</footer>
</body></html>""",
        encoding="utf-8",
    )
    return path


def make_markdown(path: Path) -> Path:
    path.write_text(
        "# Quy định bảo mật\n\n## Mật khẩu\n\nMật khẩu phải có ít nhất 12 ký tự và được đổi mỗi 90 ngày.\n\n"
        "## Thiết bị\n\n- Khóa màn hình khi rời khỏi chỗ ngồi\n- Không cắm USB lạ vào máy công ty\n",
        encoding="utf-8",
    )
    return path


def make_csv(path: Path) -> Path:
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["Phòng ban", "Trưởng phòng", "Số nhân sự"])
        writer.writerows([["Kế toán", "Nguyễn Văn An", "8"], ["Nhân sự", "Trần Thị Bình", "5"], ["Kỹ thuật", "Lê Minh Châu", "24"]])
    return path


def make_xlsx(path: Path) -> Path:
    from openpyxl import Workbook

    wb = Workbook()
    ws = wb.active
    ws.title = "Phúc lợi"
    ws.append(["Phúc lợi", "Mức hỗ trợ"])
    ws.append(["Khám sức khỏe định kỳ", "1 lần/năm"])
    ws.append(["Du lịch công ty", "5.000.000 đồng/người"])
    wb.save(path)
    return path


def make_pptx(path: Path) -> Path:
    from pptx import Presentation
    from pptx.util import Inches

    prs = Presentation()
    slide = prs.slides.add_slide(prs.slide_layouts[1])
    slide.shapes.title.text = "Kế hoạch đào tạo 2026"
    slide.placeholders[1].text = "Mỗi nhân viên tham gia tối thiểu 40 giờ đào tạo mỗi năm"
    slide2 = prs.slides.add_slide(prs.slide_layouts[5])
    slide2.shapes.title.text = "Lộ trình"
    img_path = path.with_suffix(".png")
    text_image(["Quý 1: Kỹ năng mềm", "Quý 2: An toàn thông tin"]).save(img_path)
    slide2.shapes.add_picture(str(img_path), Inches(1), Inches(2), width=Inches(7))
    img_path.unlink()
    prs.save(path)
    return path


ALL_MAKERS = {
    "handbook.docx": make_docx,
    "scan.pdf": make_scanned_pdf,
    "remote.html": make_html,
    "security.md": make_markdown,
    "departments.csv": make_csv,
    "benefits.xlsx": make_xlsx,
    "training.pptx": make_pptx,
}


def make_all(directory: Path):
    directory.mkdir(parents=True, exist_ok=True)
    return {name: maker(directory / name) for name, maker in ALL_MAKERS.items()}
