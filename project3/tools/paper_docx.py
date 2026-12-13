"""KROC 양식(HWP→docx 변환 샘플)의 문단 서식을 복제해 논문 docx를 만드는 유틸.
간단한 인라인 표기: *기울임*, **굵게**, ^{위첨자}, _{아래첨자}"""
import copy, re
import docx
from docx.oxml.ns import qn
from docx.oxml import OxmlElement
from docx.shared import Mm, Pt
from docx.text.paragraph import Paragraph
from docx.enum.text import WD_ALIGN_PARAGRAPH

TOKEN = re.compile(r"(\*\*[^*]+\*\*|\*[^*]+\*|\^\{[^}]*\}|_\{[^}]*\})")


class Paper:
    def __init__(self, template_path):
        self.d = docx.Document(template_path)
        ps = self.d.paragraphs
        find = lambda f: next(p for p in ps if f(p.text))
        self.p_title, self.p_entitle, self.p_au_kr, self.p_au_en = ps[0], ps[2], ps[3], ps[4]
        self.p_abs, self.p_kw = ps[5], ps[6]
        self.frame = [p for p in ps if p._p.pPr is not None and p._p.pPr.find(qn("w:framePr")) is not None]
        self.t_head = copy.deepcopy(find(lambda t: t.startswith("1. 서"))._p)
        self.t_sub = copy.deepcopy(find(lambda t: t.startswith("2.1 Problem"))._p)
        self.t_body = copy.deepcopy(find(lambda t: t.startswith("최근 인공지능"))._p)
        self.t_body2 = copy.deepcopy(find(lambda t: t.startswith("먼저 대상 물체를"))._p)
        # 그림·캡션 문단은 텍스트 상자 안에 있으므로 문서 전체 w:p 에서 찾는다
        allp = [Paragraph(e, self.d._body) for e in self.d.element.body.xpath(".//w:p")]
        self.t_cap = copy.deepcopy(next(p for p in allp if p.text.startswith("[Fig. 1] Overview"))._p)
        self.t_fig = copy.deepcopy(next(p for p in allp if p._p.xpath("./w:r//w:drawing") and not p._p.xpath(".//w:txbxContent"))._p)
        self.t_refh = copy.deepcopy(find(lambda t: t.strip() == "References")._p)
        self.t_ref = copy.deepcopy(find(lambda t: t.startswith("[1] Greeno"))._p)
        body = self.d.element.body
        self.sect = body.find(qn("w:sectPr"))
        # 본문(1. 서론 이후) 전부 삭제
        start = find(lambda t: t.startswith("1. 서"))._p
        kill, on = [], False
        for el in list(body):
            if el is start:
                on = True
            if on and el is not self.sect:
                kill.append(el)
        for el in kill:
            body.remove(el)
        self._clean_headers()

    # ------------------------------------------------------------ 기본 조작
    @staticmethod
    def _base_rpr(p_el):
        r = p_el.find(qn("w:r"))
        if r is not None and r.find(qn("w:rPr")) is not None:
            return copy.deepcopy(r.find(qn("w:rPr")))
        ppr = p_el.find(qn("w:pPr"))
        if ppr is not None and ppr.find(qn("w:rPr")) is not None:
            rp = copy.deepcopy(ppr.find(qn("w:rPr"))); rp.tag = qn("w:rPr"); return rp
        return OxmlElement("w:rPr")

    @staticmethod
    def _clear(p_el):
        for ch in list(p_el):
            if ch.tag != qn("w:pPr"):
                p_el.remove(ch)

    @staticmethod
    def _run(text, rpr, bold=False, italic=False, vert=None, size=None):
        r = OxmlElement("w:r"); rp = copy.deepcopy(rpr)
        for tag, on in (("w:b", bold), ("w:i", italic)):
            if on and rp.find(qn(tag)) is None:
                rp.append(OxmlElement(tag))
        if vert:
            v = OxmlElement("w:vertAlign"); v.set(qn("w:val"), vert); rp.append(v)
        if size:
            for tag in ("w:sz", "w:szCs"):
                e = rp.find(qn(tag))
                if e is None:
                    e = OxmlElement(tag); rp.append(e)
                e.set(qn("w:val"), str(int(size * 2)))
        r.append(rp)
        t = OxmlElement("w:t"); t.set(qn("xml:space"), "preserve"); t.text = text; r.append(t)
        return r

    def fill(self, p_el, text, rpr=None, size=None):
        rpr = rpr if rpr is not None else self._base_rpr(p_el)
        self._clear(p_el)
        for tok in TOKEN.split(text):
            if not tok:
                continue
            if tok.startswith("**"):
                p_el.append(self._run(tok[2:-2], rpr, bold=True, size=size))
            elif tok.startswith("*"):
                p_el.append(self._run(tok[1:-1], rpr, italic=True, size=size))
            elif tok.startswith("^{"):
                p_el.append(self._run(tok[2:-1], rpr, vert="superscript", size=size))
            elif tok.startswith("_{"):
                p_el.append(self._run(tok[2:-1], rpr, vert="subscript", size=size))
            else:
                p_el.append(self._run(tok, rpr, size=size))
        return p_el

    def _append(self, el):
        self.sect.addprevious(el); return el

    def _new(self, tmpl, text, **kw):
        p = copy.deepcopy(tmpl); rpr = self._base_rpr(tmpl)
        return self._append(self.fill(p, text, rpr, **kw))

    @staticmethod
    def _keep(p_el, nxt=True, lines=True):
        """단락을 다음 단락과 붙이고(keepNext) 단락 안에서 단이 갈라지지 않게(keepLines) 한다."""
        ppr = p_el.find(qn("w:pPr"))
        if ppr is None:
            ppr = OxmlElement("w:pPr"); p_el.insert(0, ppr)
        anchor = ppr.find(qn("w:pStyle"))
        for tag, on in (("w:keepNext", nxt), ("w:keepLines", lines)):
            if not on or ppr.find(qn(tag)) is not None:
                anchor = ppr.find(qn(tag)) if ppr.find(qn(tag)) is not None else anchor
                continue
            e = OxmlElement(tag)
            if anchor is None:
                ppr.insert(0, e)
            else:
                anchor.addnext(e)
            anchor = e
        return p_el

    # ------------------------------------------------------------ 블록
    def heading(self, t): return self._keep(self._new(self.t_head, t))
    def sub(self, t): return self._keep(self._new(self.t_sub, t))
    def body(self, t, first=False): return self._new(self.t_body if first else self.t_body2, t)
    def caption(self, t):
        """캡션: 한글이 고정폭 기본 글꼴로 벌어지지 않도록 본문 표와 같은 비례폭 '바탕'을 지정한다."""
        rpr = self._base_rpr(self.t_cap); rf = rpr.find(qn("w:rFonts"))
        if rf is None:
            rf = OxmlElement("w:rFonts"); rpr.insert(0, rf)
        rf.set(qn("w:eastAsia"), "바탕")
        p = copy.deepcopy(self.t_cap)
        ppr = p.find(qn("w:pPr")); jc = ppr.find(qn("w:jc"))
        if jc is None:
            jc = OxmlElement("w:jc"); ppr.append(jc)
        jc.set(qn("w:val"), "left")   # 짧은 한글 캡션이 양쪽 정렬로 벌어지지 않게
        return self._keep(self._append(self.fill(p, t, rpr)), nxt=False)
    def refs_head(self): return self._new(self.t_refh, "References")
    def ref(self, t): return self._new(self.t_ref, t)

    def center_line(self, t, size=None):
        """식 등 가운데 정렬 한 줄 (본문 서식, 들여쓰기 없음)."""
        p = self._new(self.t_body2, t, size=size)
        ppr = p.find(qn("w:pPr"))
        for tag in ("w:ind", "w:jc"):
            e = ppr.find(qn(tag))
            if e is not None:
                ppr.remove(e)
        ind = OxmlElement("w:ind"); ind.set(qn("w:firstLine"), "0"); ppr.append(ind)
        jc = OxmlElement("w:jc"); jc.set(qn("w:val"), "center"); ppr.append(jc)
        return p

    def figure(self, path, width_mm=76):
        p = copy.deepcopy(self.t_fig); self._clear(p)
        ppr = p.find(qn("w:pPr")); jc = ppr.find(qn("w:jc"))
        if jc is None:
            jc = OxmlElement("w:jc"); ppr.append(jc)
        jc.set(qn("w:val"), "center")
        self._append(p)
        Paragraph(p, self.d._body).add_run().add_picture(path, width=Mm(width_mm))
        return self._keep(p)   # 그림과 아래 캡션을 붙여 둔다

    def table(self, rows, col_w_mm, font_pt=7.5, header_rows=1, bold_rows=(), bold_cells=()):
        t = self.d.add_table(rows=len(rows), cols=len(rows[0]))
        self._append(t._tbl)   # 순서 유지 (sectPr 앞으로 이동)
        tblPr = t._tbl.tblPr
        prev = t._tbl.getprevious()   # 표 위 캡션을 표와 붙여 둔다
        if prev is not None and prev.tag == qn("w:p"):
            self._keep(prev)   # 캡션을 표와 붙이고 캡션 자체도 단 사이에서 갈라지지 않게
        jc = OxmlElement("w:jc"); jc.set(qn("w:val"), "center"); tblPr.append(jc)
        borders = OxmlElement("w:tblBorders")
        for side, sz in (("top", 8), ("bottom", 8)):
            e = OxmlElement(f"w:{side}"); e.set(qn("w:val"), "single"); e.set(qn("w:sz"), str(sz)); e.set(qn("w:color"), "000000")
            borders.append(e)
        for side in ("left", "right", "insideH", "insideV"):
            e = OxmlElement(f"w:{side}"); e.set(qn("w:val"), "nil"); borders.append(e)
        tblPr.append(borders)
        cm = OxmlElement("w:tblCellMar")
        for side in ("left", "right"):
            e = OxmlElement(f"w:{side}"); e.set(qn("w:w"), "40"); e.set(qn("w:type"), "dxa"); cm.append(e)
        tblPr.append(cm)
        for i, row in enumerate(rows):
            for j, val in enumerate(row):
                c = t.cell(i, j); c.width = Mm(col_w_mm[j])
                p = c.paragraphs[0]; p.alignment = WD_ALIGN_PARAGRAPH.CENTER if j else WD_ALIGN_PARAGRAPH.LEFT
                pf = p.paragraph_format; pf.space_before = Pt(0.5); pf.space_after = Pt(0.5); pf.first_line_indent = 0
                pf.line_spacing = 1.0
                pf.keep_with_next = i < len(rows) - 1   # 표가 페이지/단 사이에서 갈라지지 않게
                for k, tok in enumerate(TOKEN.split(str(val))):
                    if not tok:
                        continue
                    txt = tok
                    r = p.add_run()
                    if tok.startswith("**"):
                        txt = tok[2:-2]; r.bold = True
                    elif tok.startswith("^{"):
                        txt = tok[2:-1]; r.font.superscript = True
                    elif tok.startswith("_{"):
                        txt = tok[2:-1]; r.font.subscript = True
                    r.text = txt
                    r.font.size = Pt(font_pt); r.font.name = "Times New Roman"
                    r._r.get_or_add_rPr().get_or_add_rFonts().set(qn("w:eastAsia"), "바탕")
                    if i < header_rows or i in bold_rows or (i, j) in bold_cells:
                        r.bold = True
                if i == header_rows - 1:
                    tcPr = c._tc.get_or_add_tcPr(); b = OxmlElement("w:tcBorders")
                    e = OxmlElement("w:bottom"); e.set(qn("w:val"), "single"); e.set(qn("w:sz"), "4"); e.set(qn("w:color"), "000000")
                    b.append(e); tcPr.append(b)
        # 표 뒤 간격용 빈 줄
        sp = self._new(self.t_body2, "", size=4)
        return t

    # ------------------------------------------------------------ 머리말/첫 쪽 정보
    def _clean_headers(self):
        for rel in self.d.part.rels.values():
            if "header" in rel.reltype:
                hdr = rel.target_part.element
                for p in hdr.findall(qn("w:p")):
                    # 쪽 번호 필드만 남기고 텍스트 제거
                    has_field = p.xpath(".//w:fldSimple|.//w:instrText")
                    for t in p.xpath(".//w:t"):
                        in_field = bool(t.xpath("ancestor::w:fldSimple"))
                        if not in_field and not has_field:
                            t.text = ""
                    if has_field:
                        # 필드 결과 이외의 일반 텍스트 제거
                        runs = p.findall(qn("w:r"))
                        fld_state = 0
                        for r in runs:
                            fc = r.find(qn("w:fldChar"))
                            if fc is not None:
                                fld_state = {"begin": 1, "separate": 2, "end": 0}[fc.get(qn("w:fldCharType"))]
                                continue
                            if fld_state == 0:
                                for t in r.findall(qn("w:t")):
                                    t.text = ""

    def set_front(self, title, entitle, au_kr, au_en, abstract, keywords, affil_lines, frame_h_twips=900):
        self.fill(self.p_title._p, title)
        self.fill(self.p_entitle._p, entitle)
        self.fill(self.p_au_kr._p, au_kr)
        self.fill(self.p_au_en._p, au_en)
        r_lab = self._base_rpr(self.p_abs._p)
        runs = self.p_abs._p.findall(qn("w:r"))
        r_txt = copy.deepcopy(runs[-1].find(qn("w:rPr"))) if runs and runs[-1].find(qn("w:rPr")) is not None else r_lab
        for el, lab, txt in ((self.p_abs._p, "Abstract:", abstract), (self.p_kw._p, "Keywords:", keywords)):
            rl = self._base_rpr(el); self._clear(el)
            el.append(self._run(lab + " ", rl, bold=True))
            el.append(self._run(txt, r_txt))
        texty = [p for p in self.frame if p.text.strip()]
        for p, line in zip(texty, affil_lines):
            self.fill(p._p, line)
        for p in texty[len(affil_lines):]:
            p._p.getparent().remove(p._p)
        for p in self.frame:
            fp = p._p.pPr.find(qn("w:framePr"))
            if fp is not None:
                fp.set(qn("w:h"), str(frame_h_twips))
                fp.set(qn("w:y"), str(15699 - frame_h_twips))   # 원본 프레임 하단(15699) 유지

    def core(self, title, author):
        cp = self.d.core_properties
        cp.title, cp.author, cp.last_modified_by = title, author, author
        cp.comments = cp.subject = cp.keywords = ""

    def save(self, path):
        self.d.save(path)
