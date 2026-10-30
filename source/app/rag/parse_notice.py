"""공고문·FAQ·별지 서식 PDF → 조항 단위 청크.

공고문 번호 체계: "1. 사업 개요" → "□ 지원대상" / "◆ 제외 대상자" → "〔 필수서류 〕" → "ㅇ (연령)" / "① 이체확인증".
가장 아래 단위(ㅇ, ①, 〔 〕)가 청크 하나이고, 그 아래 "-", "※", "㉠" 줄은 청크 본문에 포함한다.
청크 ID는 사람이 읽을 수 있게 만든다: notice:3.제출서류.②, notice:2.자격요건.(연령), faq:Q36, form:서식4

표(중위소득표, 추첨 구간표)는 PyMuPDF가 칸 위치는 잘 찾지만 칸 글자가 깨져서("1 230 834 , ,"),
칸 영역에서 글자를 다시 읽어 Markdown 표로 만든다.
"""

import re
from dataclasses import dataclass, field
from pathlib import Path

import pymupdf


@dataclass
class Chunk:
    id: str
    doc_key: str  # notice | faq | form
    doc_title: str
    path: list[str]  # 상위 제목들 (인용 표시용)
    page: int
    text: str
    content_type: str = "text"  # text | table

    @property
    def heading(self) -> str:
        return " > ".join(self.path)

    def document(self) -> str:
        """검색·임베딩용 본문: 상위 제목을 앞에 붙인다."""
        return f"[{self.heading}]\n{self.text}"


@dataclass
class _Line:
    page: int
    y: float
    x: float
    text: str
    is_table: bool = False


PAGE_NO_RE = re.compile(r"^-\s*\d+\s*-$")
L1_RE = re.compile(r"^(\d{1,2})\.\s+([가-힣].*)$")
L2_RE = re.compile(r"^[□◆]\s*(.+)$")
# 마지막 절 뒤의 "< 서울시 청년월세지원 신청 개요(요약) >" 같은 별첨. 본문 속 "< 2026년 기준 중위소득표 >"는 표 제목이다
APPENDIX_RE = re.compile(r"^<\s*(.+?)\s*>$")
LAST_SECTION = 9
GROUP_RE = re.compile(r"^〔\s*(.+?)\s*〕\s*(.*)$")
ITEM_O_RE = re.compile(r"^ㅇ\s*(.+)$")
ITEM_CIRCLED_RE = re.compile(r"^([①②③④⑤⑥⑦⑧⑨⑩])\s*(.+)$")


def _title(text: str) -> str:
    """제목 줄에서 안내문(※ 이후)과 값(: 이후)을 뗀다."""
    return re.split(r"[:：※]", text, maxsplit=1)[0].strip()


def _key(text: str, index: int) -> str:
    """제목에서 ID용 짧은 키: '사 업 명 : …' → '사업명', '(연령) 19세 …' → '(연령)', 그 밖의 긴 문장 → 'o3'."""
    text = text.strip()
    m = re.match(r"^(\([^)]{1,10}\))", text)
    if m:
        return m.group(1).replace(" ", "")
    if re.search(r"[:：※]", text[:15]) or len(_title(text)) <= 12:
        return re.sub(r"\(.*?\)|\s+", "", _title(text))[:12] or f"o{index}"
    return f"o{index}"


def _page_lines(page: pymupdf.Page, page_no: int, tables: bool = True) -> list[_Line]:
    """tables=False: 표를 Markdown으로 바꾸지 않는다 (서식의 표는 데이터가 아니라 서명란 같은 배치용이라 문장이 칸 사이로 쪼개진다)."""
    tables = page.find_tables().tables if tables else []
    boxes = [pymupdf.Rect(t.bbox) for t in tables]
    out = []
    for block in page.get_text("dict")["blocks"]:
        for line in block.get("lines", []):
            text = "".join(s["text"] for s in line["spans"]).strip()
            rect = pymupdf.Rect(line["bbox"])
            if not text or PAGE_NO_RE.match(text):
                continue
            if any(b.contains(rect.tl + (1, 1)) for b in boxes):
                continue
            out.append(_Line(page_no, rect.y0, rect.x0, text))
    for t, b in zip(tables, boxes):
        rows = []
        for row in t.rows:
            cells = []
            for c in row.cells:
                cell = page.get_text("text", clip=pymupdf.Rect(c)).strip() if c else ""
                cells.append(re.sub(r"\s*\n\s*", " ", cell).replace("|", "/"))
            rows.append(cells)
        md = ["| " + " | ".join(r) + " |" for r in rows]
        md.insert(1, "|" + " --- |" * len(rows[0]))
        out.append(_Line(page_no, b.y0, b.x0, "\n".join(md), is_table=True))
    # 높이가 3pt 안쪽으로 비슷한 줄은 같은 행으로 보고 왼쪽부터 읽는다
    # (FAQ는 "Q35" 표시와 질문 첫 줄의 높이가 1~2pt 달라서, 그냥 y로 정렬하면 질문 첫 줄이 앞 질문에 붙는다)
    out.sort(key=lambda l: l.y)
    row_y, prev = 0.0, None
    keyed = []
    for l in out:
        if prev is None or l.y - prev > 3:
            row_y = l.y
        prev = l.y
        keyed.append(((row_y, l.x), l))
    return [l for _, l in sorted(keyed, key=lambda k: k[0])]


def _read_lines(pdf: Path, tables: bool = True) -> list[_Line]:
    with pymupdf.open(pdf) as doc:
        return [l for i, page in enumerate(doc, start=1) for l in _page_lines(page, i, tables)]


def parse_notice(pdf: Path, doc_title: str) -> list[Chunk]:
    chunks: list[Chunk] = []
    l1: tuple[str, str] = ("0", "공고 개요")
    last_section = appendix = item_index = 0
    l2: tuple[str, str] | None = None
    group: str | None = None
    cur: Chunk | None = None
    used: set[str] = set()

    def start(item_key: str | None, title: str | None, page: int, first: str) -> None:
        nonlocal cur
        parts = [l1[0]] + ([l2[0]] if l2 else []) + ([item_key] if item_key else [])
        cid = "notice:" + ".".join(parts)
        base, n = cid, 2
        while cid in used:
            cid, n = f"{base}~{n}", n + 1
        used.add(cid)
        head = l1[1] if l1[0].startswith("별첨") else f"{l1[0]}. {l1[1]}"
        path = [head] +([l2[1]] if l2 else []) + ([group] if group and item_key else [])
        path += [title] if title else []
        cur = Chunk(cid, "notice", doc_title, path, page, first)
        chunks.append(cur)

    for line in _read_lines(pdf):
        text = line.text
        if line.is_table:
            if cur is None:
                start(None, None, line.page, "")
            cur.text += ("\n" if cur.text else "") + text
            cur.content_type = "table"
            continue
        if (m := L1_RE.match(text)) and int(m.group(1)) == last_section + 1:
            last_section = int(m.group(1))
            l1, l2, group, item_index = (m.group(1), m.group(2).strip()), None, None, 0
            start(None, None, line.page, "")
            continue
        if last_section >= LAST_SECTION and (m := APPENDIX_RE.match(text)):
            appendix += 1
            l1, l2, group, item_index = (f"별첨{appendix}", m.group(1)), None, None, 0
            start(None, None, line.page, "")
            continue
        if m := L2_RE.match(text):
            title = m.group(1).strip()
            l2, group, item_index = (_key(title, 0), _title(title)), None, 0
            start(None, None, line.page, text)
            continue
        if m := GROUP_RE.match(text):
            group = m.group(1)
            item_index += 1
            start(_key(group, item_index), None, line.page, text)
            continue
        if (m := ITEM_CIRCLED_RE.match(text)) or (m := ITEM_O_RE.match(text)):
            body = m.group(m.lastindex)
            item_index += 1
            key = m.group(1) if m.re is ITEM_CIRCLED_RE else _key(body, item_index)
            title = (m.group(1) + " " if m.re is ITEM_CIRCLED_RE else "") + _title(body)
            start(key, title[:40], line.page, text)
            continue
        if cur is None:
            start(None, None, line.page, "")
        cur.text += ("\n" if cur.text else "") + text

    return [c for c in chunks if c.text.strip()]


FAQ_Q_RE = re.compile(r"^Q(\d{1,3})$")
FAQ_SECTION_RE = re.compile(r"^(.{2,20}) 관련 Q&A$")


def parse_faq(pdf: Path, doc_title: str) -> list[Chunk]:
    """앞쪽 목차는 건너뛰고, "Q1"만 있는 줄부터 질문·답변을 청크로 나눈다."""
    chunks: list[Chunk] = []
    bodies: list[list[_Line]] = []
    pending: list[_Line] = []
    section = "기타"
    started = False
    for line in _read_lines(pdf):
        text = line.text
        if m := FAQ_Q_RE.match(text):
            started = True
            # "Q47" 표시는 질문 여러 줄의 세로 가운데에 있어, 질문 첫 줄이 표시보다 위에 있다.
            # 앞 질문 끝에 붙은, 같은 쪽·표시 위 22pt(세 줄 질문) 안·오른쪽 칸의 줄을 새 질문으로 옮긴다.
            # (앞 답변의 마지막 줄은 다음 Q 표시와 30pt 넘게 떨어져 있다)
            moved: list[_Line] = []
            prev = bodies[-1] if bodies else pending
            if prev:
                while prev and prev[-1].page == line.page and line.y - 22 <= prev[-1].y <= line.y \
                        and prev[-1].x > line.x + 20:
                    moved.insert(0, prev.pop())
            chunks.append(Chunk(f"faq:Q{m.group(1)}", "faq", doc_title, [section, f"Q{m.group(1)}"], line.page, ""))
            bodies.append(moved)
            continue
        if m := FAQ_SECTION_RE.match(text):
            section = re.sub(r"^[^가-힣]+", "", m.group(1)).strip()
            continue
        if not started:  # 목차. 첫 질문(Q1)의 첫 줄은 "Q1" 표시보다 먼저 나오므로 남겨 둔다
            pending.append(line)
            continue
        if bodies and text != "A":  # "A"는 왼쪽 칸의 답변 표시라 본문 순서와 섞인다
            bodies[-1].append(line)
    for c, body in zip(chunks, bodies):
        c.text = "\n".join(l.text for l in body)
    for c in chunks:
        question, _, answer = c.text.partition("\n◦")
        question = question.replace("\n", " ")
        c.path[-1] = f"{c.id.split(':')[1]}. {question}"[:90]
        if answer:
            c.text = f"Q. {question}\nA. ◦{answer}"
    return chunks


FORM_RE = re.compile(r"^\[서식(\d+)\]\s*(.+)$")


def parse_forms(pdf: Path, doc_title: str) -> list[Chunk]:
    chunks: list[Chunk] = []
    cur: Chunk | None = None
    for line in _read_lines(pdf, tables=False):
        if m := FORM_RE.match(line.text):
            cur = Chunk(f"form:서식{m.group(1)}", "form", doc_title, [f"서식{m.group(1)} {m.group(2)}"], line.page, "")
            chunks.append(cur)
            continue
        if cur is not None:
            cur.text += ("\n" if cur.text else "") + line.text
    return chunks
