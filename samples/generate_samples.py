"""Generate realistic sample Question Paper and Answer Sheet PNGs for testing SAGE 2.0 OCR & grading."""

from __future__ import annotations

from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

OUT_DIR = Path(__file__).resolve().parent


def _render_document(lines: list[str], out_path: Path, title: str) -> Path:
    width, height = 1200, 1500
    img = Image.new("RGB", (width, height), color=(252, 252, 250))
    draw = ImageDraw.Draw(img)

    try:
        font_title = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 34)
        font_body = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 24)
    except Exception:
        font_title = ImageFont.load_default()
        font_body = ImageFont.load_default()

    draw.text((70, 60), title, fill=(15, 23, 42), font=font_title)
    draw.line([(70, 112), (1130, 112)], fill=(100, 116, 139), width=2)

    y = 140
    for line in lines:
        draw.text((70, y), line, fill=(20, 20, 30), font=font_body)
        y += 42

    img.save(out_path)
    return out_path


def main() -> None:
    qp_lines = [
        "Q1. What is the primary function of the ARP (Address Resolution Protocol)? [2]",
        "",
        "Q2. Differentiate between TCP and UDP. Provide at least three key differences. [3]",
        "",
        "Q3. Explain the ISO-OSI Reference Model in detail. Briefly describe the",
        "responsibility of each of the seven layers. [6]",
    ]
    ans_lines = [
        "Ans 1: The primary function of ARP (Address Resolution Protocol) is to find out",
        "the MAC address of a device when we already know its IP address. It sends a",
        "broadcast message to the local network.",
        "",
        "Ans 2: Differences between TCP and UDP are:",
        "1. TCP is a connection-oriented protocol but UDP is connectionless.",
        "2. TCP is reliable because it sends acknowledgements, but UDP is unreliable.",
        "3. TCP is slower than UDP. Example of UDP is live video streaming.",
        "",
        "Ans 3: The ISO-OSI model has 7 layers from bottom to top:",
        "1. Physical Layer: Deals with cables and raw bits (0s and 1s).",
        "2. Data Link Layer: Node to node delivery, uses MAC addresses.",
        "3. Network Layer: Responsible for routing packets using IP.",
        "4. Transport Layer: End-to-end delivery (TCP/UDP works here).",
        "5. Session Layer: Maintains sessions between applications.",
    ]

    qp_path = _render_document(qp_lines, OUT_DIR / "sample_question_paper.png", "CS-301 Computer Networks - Midterm Exam")
    as_path = _render_document(ans_lines, OUT_DIR / "sample_answer_sheet.png", "Student Answer Sheet - Roll #42 (Aarav Sharma)")
    print(f"Generated:\n- {qp_path}\n- {as_path}")


if __name__ == "__main__":
    main()
