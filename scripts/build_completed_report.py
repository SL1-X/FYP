from __future__ import annotations

from pathlib import Path
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.shared import Inches, Pt, RGBColor
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "reports" / "CAT405_Final_Report_Draft_20260519.docx"
ASSETS = ROOT / "report_assets"
ASSETS.mkdir(exist_ok=True)

BLUE = RGBColor(46, 116, 181)
DARK_BLUE = RGBColor(31, 77, 120)
INK = RGBColor(20, 32, 44)
MUTED = RGBColor(90, 98, 110)
LIGHT = "F2F4F7"
BORDER = "D9E2EC"


def set_cell_shading(cell, fill: str):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = tc_pr.find(qn("w:shd"))
    if shd is None:
        shd = OxmlElement("w:shd")
        tc_pr.append(shd)
    shd.set(qn("w:fill"), fill)


def set_cell_text(cell, text: str, bold=False, color=None, size=9.5):
    cell.text = ""
    p = cell.paragraphs[0]
    p.paragraph_format.space_after = Pt(0)
    run = p.add_run(text)
    run.bold = bold
    run.font.size = Pt(size)
    run.font.name = "Calibri"
    run._element.rPr.rFonts.set(qn("w:ascii"), "Calibri")
    run._element.rPr.rFonts.set(qn("w:hAnsi"), "Calibri")
    if color:
        run.font.color.rgb = color
    cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER


def add_table(doc, headers, rows, widths=None, caption=None):
    if caption:
        p = doc.add_paragraph(caption, style="Caption")
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    table = doc.add_table(rows=1, cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.style = "Table Grid"
    table.autofit = False
    hdr = table.rows[0].cells
    for i, h in enumerate(headers):
        set_cell_shading(hdr[i], LIGHT)
        set_cell_text(hdr[i], str(h), bold=True, color=INK, size=9)
        if widths:
            hdr[i].width = Inches(widths[i])
    for row in rows:
        cells = table.add_row().cells
        for i, v in enumerate(row):
            set_cell_text(cells[i], str(v), size=8.8)
            if widths:
                cells[i].width = Inches(widths[i])
    doc.add_paragraph()
    return table


def add_para(doc, text, style=None, bold_prefix=None):
    p = doc.add_paragraph(style=style)
    p.paragraph_format.space_after = Pt(6)
    if bold_prefix and text.startswith(bold_prefix):
        r = p.add_run(bold_prefix)
        r.bold = True
        p.add_run(text[len(bold_prefix):])
    else:
        p.add_run(text)
    return p


def add_bullets(doc, items):
    for item in items:
        p = doc.add_paragraph(style="List Bullet")
        p.add_run(item)


def add_numbered(doc, items):
    for item in items:
        p = doc.add_paragraph(style="List Number")
        p.add_run(item)


def set_styles(doc):
    styles = doc.styles
    normal = styles["Normal"]
    normal.font.name = "Calibri"
    normal._element.rPr.rFonts.set(qn("w:ascii"), "Calibri")
    normal._element.rPr.rFonts.set(qn("w:hAnsi"), "Calibri")
    normal.font.size = Pt(11)
    normal.font.color.rgb = INK
    normal.paragraph_format.line_spacing = 1.10
    normal.paragraph_format.space_after = Pt(6)

    for name, size, color, before, after in [
        ("Title", 22, INK, 0, 8),
        ("Heading 1", 16, BLUE, 16, 8),
        ("Heading 2", 13, BLUE, 12, 6),
        ("Heading 3", 12, DARK_BLUE, 8, 4),
    ]:
        st = styles[name]
        st.font.name = "Calibri"
        st._element.rPr.rFonts.set(qn("w:ascii"), "Calibri")
        st._element.rPr.rFonts.set(qn("w:hAnsi"), "Calibri")
        st.font.size = Pt(size)
        st.font.color.rgb = color
        st.font.bold = name.startswith("Heading")
        st.paragraph_format.space_before = Pt(before)
        st.paragraph_format.space_after = Pt(after)

    styles["Caption"].font.name = "Calibri"
    styles["Caption"].font.size = Pt(9)
    styles["Caption"].font.italic = True
    styles["Caption"].font.color.rgb = MUTED


def add_section_header_footer(doc):
    section = doc.sections[0]
    section.top_margin = Inches(1)
    section.bottom_margin = Inches(1)
    section.left_margin = Inches(1)
    section.right_margin = Inches(1)
    section.header_distance = Inches(0.492)
    section.footer_distance = Inches(0.492)
    header = section.header.paragraphs[0]
    header.text = "CAT405 Intelligent Computing Major Project | Final Report"
    header.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    for r in header.runs:
        r.font.size = Pt(8)
        r.font.color.rgb = MUTED
    footer = section.footer.paragraphs[0]
    footer.text = "Intelligent Document Q&A and Knowledge Base System"
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for r in footer.runs:
        r.font.size = Pt(8)
        r.font.color.rgb = MUTED


def font(size=24, bold=False):
    candidates = [
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf" if bold else "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/Library/Fonts/Arial.ttf",
    ]
    for p in candidates:
        try:
            return ImageFont.truetype(p, size=size)
        except Exception:
            pass
    return ImageFont.load_default()


def draw_box(draw, xy, text, fill="#F7FAFC", outline="#2E74B5", text_color="#102A43"):
    x1, y1, x2, y2 = xy
    draw.rounded_rectangle(xy, radius=16, fill=fill, outline=outline, width=3)
    f = font(22, bold=True)
    words = text.split()
    lines, cur = [], ""
    for w in words:
        test = (cur + " " + w).strip()
        if draw.textbbox((0,0), test, font=f)[2] - draw.textbbox((0,0), test, font=f)[0] < (x2-x1-30):
            cur = test
        else:
            lines.append(cur); cur = w
    if cur: lines.append(cur)
    total_h = len(lines) * 28
    y = y1 + (y2-y1-total_h)/2
    for line in lines:
        bbox = draw.textbbox((0,0), line, font=f)
        draw.text((x1+(x2-x1-(bbox[2]-bbox[0]))/2, y), line, font=f, fill=text_color)
        y += 28


def arrow(draw, start, end, color="#52616B"):
    draw.line([start, end], fill=color, width=4)
    import math
    angle = math.atan2(end[1]-start[1], end[0]-start[0])
    L = 14
    for a in [angle + 2.7, angle - 2.7]:
        draw.line([end, (end[0]-L*math.cos(a), end[1]-L*math.sin(a))], fill=color, width=4)


def make_architecture_diagram():
    path = ASSETS / "architecture.png"
    img = Image.new("RGB", (1400, 820), "white")
    d = ImageDraw.Draw(img)
    title_f = font(34, bold=True)
    d.text((50, 35), "Overall System Architecture", font=title_f, fill="#102A43")
    boxes = {
        "User / Browser": (80, 150, 310, 260),
        "Flask Web Layer\nBlueprint Routes": (430, 150, 720, 260),
        "Service Layer\nKB / Document / Chat": (840, 150, 1180, 260),
        "Storage\nLocal / MinIO": (120, 430, 390, 540),
        "MySQL\nUsers, KB, Docs, Sessions": (520, 430, 850, 540),
        "Chroma / Milvus\nVector Store": (970, 430, 1280, 540),
        "LLM + Embedding\nDeepSeek / OpenAI / HF": (520, 640, 890, 750),
    }
    for text, xy in boxes.items():
        draw_box(d, xy, text.replace("\n", " "))
    arrow(d, (310,205), (430,205)); arrow(d, (720,205), (840,205))
    arrow(d, (1000,260), (1110,430)); arrow(d, (1010,540), (800,640))
    arrow(d, (640,260), (660,430)); arrow(d, (570,260), (250,430))
    arrow(d, (660,540), (700,640)); arrow(d, (890,700), (1040,540))
    img.save(path)
    return path


def make_pipeline_diagram():
    path = ASSETS / "pipeline.png"
    img = Image.new("RGB", (1500, 760), "white")
    d = ImageDraw.Draw(img)
    d.text((50, 35), "Document Processing and Question Answering Pipeline", font=font(34, True), fill="#102A43")
    steps = [
        "Upload\nPDF/DOCX/TXT/MD", "Extract & Clean\nText", "Parent-Child\nChunking", "Embedding &\nIndexing", "Retrieve\nBM25 / Vector / Hybrid", "Rerank &\nEvaluate", "Generate\nGrounded Answer"
    ]
    x = 40
    centers = []
    for s in steps:
        xy=(x, 210, x+180, 340); draw_box(d, xy, s.replace("\n", " "), fill="#F8FBFF")
        centers.append((x+180,275)); x += 210
    for i in range(len(centers)-1): arrow(d, centers[i], (centers[i][0]+30, centers[i][1]))
    y=500
    draw_box(d, (180,y,500,y+110), "Answer Comparison Scores")
    draw_box(d, (610,y,930,y+110), "Evidence Sources and Citations")
    draw_box(d, (1040,y,1360,y+110), "Final User Interface Output")
    arrow(d, (750,340), (340,500)); arrow(d, (1030,340), (770,500)); arrow(d, (1240,340), (1200,500))
    img.save(path)
    return path


def cover(doc):
    for _ in range(3): doc.add_paragraph()
    p = doc.add_paragraph("School of Computer Sciences")
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.runs[0].font.size = Pt(16); p.runs[0].bold = True
    p = doc.add_paragraph("CAT405 Intelligent Computing Major Project")
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.runs[0].font.size = Pt(14)
    p = doc.add_paragraph("Final Report")
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.runs[0].font.size = Pt(18); p.runs[0].bold = True
    for _ in range(2): doc.add_paragraph()
    p = doc.add_paragraph("IC25260147")
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.runs[0].font.size = Pt(13); p.runs[0].bold = True
    p = doc.add_paragraph("Intelligent Document Q&A and Knowledge Base System")
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.runs[0].font.size = Pt(22); p.runs[0].bold = True; p.runs[0].font.color.rgb = BLUE
    for _ in range(3): doc.add_paragraph()
    rows = [
        ["Student's Name", "FU SHENAO"],
        ["Student's Matric No.", "165322"],
        ["Supervisor", "Cheah Yu-N"],
        ["Examiner", "Mohd Nadhir Ab Wahab, Dr."],
        ["Academic Session", "2025/2026"],
    ]
    add_table(doc, ["Item", "Details"], rows, [2.1, 4.0])
    doc.add_page_break()


def front_matter(doc):
    doc.add_heading("DECLARATION", level=1)
    add_para(doc, "I declare that the following is my own work and does not contain any unacknowledged work from any other sources. This report was undertaken to fulfill the requirements of the Undergraduate Major Project for the Bachelor of Science in Computer Science (Honors) program at Universiti Sains Malaysia.")
    add_para(doc, "Signature: ______________________________")
    add_para(doc, "Name: FU SHENAO")
    add_para(doc, "Date: 15 December 2025")
    doc.add_page_break()

    doc.add_heading("ABSTRAK", level=1)
    add_para(doc, "Projek ini membangunkan satu sistem soal jawab dokumen dan pangkalan pengetahuan pintar berasaskan pendekatan Retrieval-Augmented Generation (RAG). Sistem ini membolehkan pengguna memuat naik dokumen seperti PDF, DOCX, TXT dan MD, kemudian mengemukakan soalan dalam bahasa semula jadi untuk mendapatkan jawapan yang disokong oleh kandungan dokumen. Masalah utama yang ditangani ialah kesukaran mencari maklumat khusus dalam dokumen panjang, kelemahan carian kata kunci semata-mata, dan risiko jawapan model bahasa besar yang tidak berasaskan bukti.")
    add_para(doc, "Sistem yang dibangunkan menggunakan Flask sebagai rangka kerja web, MySQL untuk penyimpanan data berstruktur, storan tempatan atau MinIO untuk fail, serta Chroma atau Milvus sebagai pangkalan data vektor. Dokumen yang dimuat naik diproses melalui pengekstrakan teks, pembersihan, pembahagian parent-child chunk, pembinaan embedding dan pengindeksan. Untuk menjawab soalan, sistem menyokong carian BM25, carian vektor, carian hibrid menggunakan Reciprocal Rank Fusion, serta model reranker CrossEncoder. Jawapan yang dijana dinilai menggunakan metrik seperti keyakinan retriever, groundedness, correctness, completeness dan coverage tuntutan.")
    add_para(doc, "Keputusan eksperimen menunjukkan bahawa penalaan parameter dan latihan komponen retrieval dapat meningkatkan prestasi sistem. Contohnya, konfigurasi hibrid top-k 10 mencapai hit rate 0.7059 pada set penilaian v2, manakala model reranker peringkat kedua mencapai F1 ujian 0.9324. Sistem ini menyumbang kepada akses pengetahuan yang lebih cekap, telus dan boleh disemak semula, khususnya untuk dokumen akademik dan teknikal.")
    doc.add_page_break()

    doc.add_heading("Abstract", level=1)
    add_para(doc, "This project develops an intelligent document question-answering and knowledge base system using Retrieval-Augmented Generation (RAG). The system allows users to upload documents, manage personal knowledge bases, ask natural language questions, and receive answers grounded in retrieved evidence. The project addresses three practical issues: the difficulty of finding information in long documents, the limitations of pure keyword search, and the risk of unsupported answers from large language models.")
    add_para(doc, "The final system is implemented as a Flask web application with modular services for authentication, knowledge base management, document processing, retrieval, chat sessions, settings, and evaluation. Uploaded PDF, DOCX, TXT, and MD files are extracted, cleaned, split into parent-child chunks, embedded, and indexed in a vector database. The system supports local and MinIO storage, MySQL database persistence, Chroma or Milvus vector storage, BM25 keyword retrieval, semantic vector retrieval, hybrid retrieval using Reciprocal Rank Fusion, CrossEncoder reranking, and LLM-based answer generation through DeepSeek, OpenAI-compatible, or Ollama-compatible providers.")
    add_para(doc, "The evaluation framework compares retrieval and answer quality using hit rate, recall, precision, MRR, NDCG, latency, claim recall, groundedness, correctness, and abstention behaviour for unanswerable questions. Experimental logs show that tuned retrieval settings improved v2 hybrid retrieval from 0.4118 hit rate at top-k 5 to 0.7059 hit rate at top-k 10, while staged reranker training achieved 0.9324 test F1 in the second stage. The completed system demonstrates a transparent and extensible approach for document-grounded question answering and supports future improvement through better datasets, stronger reranking, and richer evaluation.")
    doc.add_page_break()

    doc.add_heading("ACKNOWLEDGEMENTS", level=1)
    add_para(doc, "I would like to express my sincere gratitude to my supervisor, Cheah Yu-N, for guidance and feedback throughout the development of this project. I also thank the School of Computer Sciences, Universiti Sains Malaysia, for providing the academic environment and structure needed to complete this major project.")
    add_para(doc, "I am grateful to my examiner, Dr. Mohd Nadhir Ab Wahab, for reviewing the project work and report. I would also like to thank my classmates, friends, and family for their support during the design, implementation, testing, and documentation stages. Their encouragement helped me continue improving the system when implementation and evaluation became challenging.")
    add_para(doc, "Finally, I acknowledge the open-source tools and research communities behind Flask, LangChain, Chroma, sentence-transformers, BM25, and related retrieval-augmented generation methods. These tools and ideas provided the foundation for the practical system developed in this project.")
    doc.add_page_break()

    doc.add_heading("TABLE OF CONTENTS", level=1)
    toc = [
        "Declaration", "Abstrak", "Abstract", "Acknowledgements", "List of Figures", "List of Tables",
        "Chapter 1: Introduction", "Chapter 2: Background and Related Work", "Chapter 3: System Requirements",
        "Chapter 4: System Design and Implementation", "Chapter 5: System Testing and Evaluation", "Chapter 6: SDG Alignment",
        "Chapter 7: Conclusion and Future Work", "References", "Appendices"
    ]
    for item in toc:
        add_para(doc, item)
    doc.add_page_break()

    doc.add_heading("LIST OF FIGURES", level=1)
    add_para(doc, "Figure 4.1 Overall System Architecture")
    add_para(doc, "Figure 4.2 Document Processing and Question Answering Pipeline")
    doc.add_heading("LIST OF TABLES", level=1)
    for t in ["Table 1.1 Achievement of Objectives", "Table 3.1 Functional Requirements", "Table 3.2 Non-Functional Requirements", "Table 4.1 Module Responsibilities", "Table 5.1 Retrieval Evaluation Results", "Table 5.2 Embedding Training Results", "Table 5.3 Reranker Training Results", "Table 7.1 Objective Achievement Summary"]:
        add_para(doc, t)
    doc.add_page_break()


def chapter1(doc):
    doc.add_heading("Chapter 1: Introduction", level=1)
    sections = [
        ("1.1 Project Background", [
            "Digital information is increasing rapidly in academic, business, and professional environments. Students, researchers, and professionals often need to extract specific information from long documents such as papers, reports, manuals, and technical files. Manual reading is slow and inefficient, especially when the user does not know the exact location or wording of the required information.",
            "Traditional keyword search is useful when the query terms appear directly in the document, but it is limited when the user expresses the same meaning with different words. Recent progress in large language models enables fluent answers, but a general LLM may generate statements that are not supported by the user's documents. This project therefore adopts Retrieval-Augmented Generation, where relevant document chunks are retrieved first and then used as evidence for answer generation."
        ]),
        ("1.2 Problem Statement", [
            "The first problem is the lack of a complete document processing workflow. Users need an end-to-end system that can upload files, extract text, split content, index chunks, retrieve evidence, and generate answers without manual preprocessing.",
            "The second problem is the limitation of a single retrieval pipeline. BM25 is strong for exact lexical matching, while vector retrieval is stronger for semantic matching. Depending on the question type and document wording, either method may fail alone.",
            "The third problem is weak evaluation and transparency. Many systems only return a final answer without showing evidence, confidence, or comparison across retrieval strategies. This reduces user trust in academic or professional tasks where the answer must be verifiable."
        ]),
        ("1.3 Motivation", [
            "The motivation of this project is to help users interact with their own documents more efficiently and reliably. Instead of reading long files manually, users can ask natural language questions and receive evidence-based answers. The project is also motivated by the need to compare keyword retrieval and semantic retrieval in the same system, and to expose evaluation signals that help users understand why an answer is selected."
        ]),
        ("1.4 Project Objectives", [
            "The main objective is to develop an intelligent document question-answering and knowledge base system that supports document upload, retrieval, generation, answer comparison, and evaluation. The specific objectives are to construct a robust document processing workflow, integrate dual retrieval and generation pipelines, design an evaluation framework, and implement a transparent answer comparison and selection module."
        ]),
    ]
    for title, paras in sections:
        doc.add_heading(title, level=2)
        for p in paras: add_para(doc, p)
    add_table(doc, ["Objective", "Achievement in Final System"], [
        ["Document processing workflow", "Implemented upload, parsing, cleaning, parent-child chunking, embedding, indexing, and status tracking."],
        ["Dual retrieval and generation", "Implemented keyword, vector, hybrid, and agentic-style retrieval paths with LLM-based generation."],
        ["Evaluation framework", "Implemented retrieval metrics, answer quality scoring, claim-level evidence checks, and optional CrossEncoder judge evaluation."],
        ["Transparent answer selection", "The system stores and displays evidence sources, scores, retrieval metadata, and selected answer mode."],
    ], [2.1, 4.0], "Table 1.1 Achievement of Objectives")
    doc.add_heading("1.5 Project Scope", level=2)
    add_bullets(doc, [
        "The system supports PDF, DOCX, TXT, and MD document formats.",
        "The system focuses on text-based document question answering rather than scanned image understanding.",
        "The system includes user authentication, knowledge base management, document management, retrieval, chat sessions, and settings.",
        "The system compares retrieval behaviour using offline evaluation datasets and logs.",
        "The system is not intended to replace expert judgement in high-risk legal, medical, or financial decisions."
    ])
    doc.add_heading("1.6 Final System Overview", level=2)
    add_para(doc, "The final system is a web-based RAG application. It accepts uploaded documents, stores file and metadata records, parses text, creates retrieval chunks, indexes them in a vector store, and answers user questions through retrieval and LLM generation. The system uses BM25 for lexical retrieval, embeddings for semantic retrieval, RRF for hybrid fusion, CrossEncoder reranking for result refinement, and an evaluation module for scoring answer support.")
    doc.add_heading("1.7 Significance of the Project", level=2)
    add_para(doc, "The project is significant because it transforms static documents into interactive knowledge bases. It contributes a practical implementation of document-grounded question answering and demonstrates how retrieval, reranking, and evidence evaluation can improve transparency in AI-assisted knowledge access.")
    doc.add_page_break()


def chapter2(doc):
    doc.add_heading("Chapter 2: Background and Related Work", level=1)
    topics = [
        ("2.1 Traditional Search Systems", "Traditional search systems retrieve information by matching query terms with document terms. TF-IDF and BM25 are representative lexical methods. These methods are efficient and interpretable, but they are less effective when users ask semantically related questions using different wording."),
        ("2.2 Document Question-Answering Systems", "Document question-answering systems aim to return direct answers instead of document lists. Early systems extracted answer spans, while modern systems combine retrieval and generation. The main challenge is ensuring that generated answers remain grounded in document evidence."),
        ("2.3 Large Language Models", "Large language models can generate fluent natural language answers, summarize text, and follow instructions. However, without external evidence, they may hallucinate. In this project, the LLM is used only after retrieval supplies document context."),
        ("2.4 Retrieval-Augmented Generation", "RAG combines a retriever with a generator. The retriever selects relevant chunks from a knowledge base, and the generator produces an answer based on those chunks. RAG reduces the need to place an entire long document in the prompt and makes source citation possible."),
        ("2.5 Sentence Embeddings and Vector Databases", "Embedding models convert text into dense vectors so that semantically similar queries and chunks can be compared. Vector databases such as Chroma and Milvus store these vectors and support similarity search at scale."),
        ("2.6 Hybrid Retrieval and Reranking", "Hybrid retrieval combines lexical and semantic signals. Reciprocal Rank Fusion is useful because it merges ranked lists without requiring the raw scores to be directly comparable. CrossEncoder reranking further improves precision by scoring query-document pairs jointly."),
        ("2.7 Evaluation of RAG Systems", "Evaluation must cover both retrieval quality and answer quality. Retrieval metrics include hit rate, recall, precision, MRR, and NDCG. Answer metrics include groundedness, correctness, completeness, citation coverage, abstention behaviour, and latency."),
    ]
    for title, text in topics:
        doc.add_heading(title, level=2); add_para(doc, text)
    add_table(doc, ["Method", "Strength", "Weakness", "Use in This Project"], [
        ["BM25", "Fast and effective for exact terms", "Limited semantic understanding", "Keyword baseline and hybrid component"],
        ["Vector retrieval", "Captures semantic similarity", "Depends on embedding quality", "Main RAG retriever"],
        ["Hybrid RRF", "Balances lexical and semantic evidence", "Requires parameter tuning", "Default retrieval strategy"],
        ["CrossEncoder reranker", "Improves relevance ordering", "More computationally expensive", "Optional reranking layer"],
        ["LLM generation", "Produces readable answers", "May hallucinate without evidence", "Answer generation from retrieved context"],
    ], [1.1, 1.5, 1.6, 2.0], "Table 2.1 Comparison of Existing Methods")
    doc.add_heading("2.8 Summary", level=2)
    add_para(doc, "The reviewed methods show that no single technique is sufficient for robust document question answering. The final system therefore combines document processing, BM25, vector search, hybrid fusion, reranking, LLM generation, and evaluation into one integrated workflow.")
    doc.add_page_break()


def chapter3(doc):
    doc.add_heading("Chapter 3: System Requirements", level=1)
    add_para(doc, "This chapter defines the capabilities, functional requirements, non-functional requirements, use cases, and constraints of the final system.")
    doc.add_heading("3.1 System Capabilities", level=2)
    add_bullets(doc, [
        "User account management including registration, login, logout, and password reset.",
        "Knowledge base creation, editing, listing, deletion, cover image handling, and ownership checks.",
        "Document upload, asynchronous processing, status tracking, chunk inspection, and deletion.",
        "Question answering using normal chat or knowledge-base grounded RAG chat.",
        "Configurable retrieval mode, top-k, vector threshold, keyword threshold, vector weight, LLM provider, and embedding provider.",
        "Evaluation utilities for retrieval, answer support, embedding training, reranker training, and judge training."
    ])
    add_table(doc, ["ID", "Functional Requirement", "Description"], [
        ["FR1", "User authentication", "Users can register, log in, log out, and reset passwords."],
        ["FR2", "Knowledge base management", "Users can create, update, list, view, and delete knowledge bases."],
        ["FR3", "Document upload", "Users can upload one or more supported documents to a knowledge base."],
        ["FR4", "Document preprocessing", "The system extracts, cleans, chunks, embeds, and indexes document content."],
        ["FR5", "Retrieval", "The system supports vector, keyword, hybrid, and agentic retrieval modes."],
        ["FR6", "Answer generation", "The system generates answers from retrieved evidence using an LLM."],
        ["FR7", "Answer evaluation", "The system computes retrieval confidence and answer quality scores."],
        ["FR8", "Result display", "The system displays answers, evidence sources, and metadata to users."],
    ], [0.6, 1.7, 3.8], "Table 3.1 Functional Requirements")
    add_table(doc, ["ID", "Non-Functional Requirement", "Description"], [
        ["NFR1", "Performance", "Retrieval and answer generation should remain responsive for interactive use."],
        ["NFR2", "Usability", "The web interface should make uploading, asking, and reviewing evidence straightforward."],
        ["NFR3", "Reliability", "Document processing failures should be captured and shown through status and error fields."],
        ["NFR4", "Security", "User ownership checks and password hashing protect user data."],
        ["NFR5", "Scalability", "Chroma/Milvus and MinIO options support different deployment sizes."],
        ["NFR6", "Maintainability", "Blueprints, services, models, and utility modules are separated by responsibility."],
        ["NFR7", "Transparency", "Sources, scores, and evaluation metadata are retained for answer inspection."],
    ], [0.6, 2.1, 3.4], "Table 3.2 Non-Functional Requirements")
    doc.add_heading("3.2 Use Case Summary", level=2)
    add_table(doc, ["Use Case", "Actor", "Main Flow"], [
        ["UC1 Upload Document", "Authenticated user", "Select knowledge base, upload file, create document record, start processing."],
        ["UC2 Process Document", "System", "Download file, parse text, split into chunks, index in vector store, update status."],
        ["UC3 Ask Question", "Authenticated user", "Submit question and settings, retrieve evidence, generate answer."],
        ["UC4 Compare Answers", "System", "Run selected retrieval modes, score answers, choose best supported output."],
        ["UC5 View Evidence", "Authenticated user", "Inspect cited chunks, source documents, scores, and metadata."],
    ], [1.3, 1.3, 3.5])
    doc.add_heading("3.3 System Constraints", level=2)
    add_bullets(doc, [
        "The system mainly handles extractable text and does not focus on OCR for scanned documents.",
        "Generated answers depend on the quality of document extraction, chunking, retrieval, and LLM output.",
        "Large models and rerankers may require additional memory and computation.",
        "External LLM providers require valid API configuration and network availability."
    ])
    doc.add_page_break()


def chapter4(doc):
    doc.add_heading("Chapter 4: System Design and Implementation", level=1)
    doc.add_heading("4.1 Introduction", level=2)
    add_para(doc, "This chapter explains how the final system is designed and implemented based on the completed project in the repository. The implementation follows a modular Flask architecture and focuses on practical document-grounded question answering rather than a standalone chatbot.")
    arch = make_architecture_diagram()
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run().add_picture(str(arch), width=Inches(6.3))
    p = doc.add_paragraph("Figure 4.1 Overall System Architecture", style="Caption"); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    doc.add_heading("4.2 Overall System Architecture", level=2)
    add_para(doc, "The overall architecture contains four layers. The presentation layer provides HTML pages and JSON APIs. The application layer contains blueprints and services for authentication, knowledge base management, document processing, retrieval, generation, settings, and evaluation. The persistence layer stores structured records in MySQL and uploaded files in local storage or MinIO. The retrieval layer stores embeddings and metadata in Chroma by default or Milvus optionally. External model providers supply embeddings, reranking, and answer generation.")
    doc.add_heading("4.3 System Modules", level=2)
    add_para(doc, "The implementation is divided into focused modules so that the system can be extended and tested more easily. The `auth` blueprint handles registration and login. The `knowledgebase` and `document` blueprints manage user-owned knowledge bases and file uploads. The `chat` blueprint exposes streaming question-answering endpoints. Service classes implement business logic for parsing, chunking, retrieval, generation, evaluation, storage, and chat session persistence.")
    add_table(doc, ["Layer", "Main Components", "Responsibility"], [
        ["Presentation", "HTML templates and Flask routes", "Display pages and expose API endpoints."],
        ["Application services", "DocumentService, KnowledgebaseService, RAGService, RetrievalService", "Coordinate upload, processing, retrieval, generation, and evaluation."],
        ["Data persistence", "MySQL models", "Store users, settings, knowledge bases, documents, sessions, and messages."],
        ["Retrieval storage", "Chroma or Milvus", "Store embeddings and metadata for chunks."],
        ["External AI", "DeepSeek/OpenAI/Ollama, HuggingFace embeddings, CrossEncoder", "Provide generation, embeddings, and reranking."],
    ], [1.2, 2.2, 2.7], "Table 4.1 Module Responsibilities")
    doc.add_heading("4.4 Document Processing Implementation", level=2)
    add_para(doc, "Document processing starts when a user uploads one or more files to a knowledge base. The system validates file type and size, stores the original file under a knowledge-base-specific path, creates a pending document record, and starts asynchronous processing by `ThreadPoolExecutor`. This design avoids blocking the web request while still giving the user status visibility.")
    add_para(doc, "The PDF pipeline is not limited to one parser. Before parsing, the loader performs a lightweight preflight check to distinguish text-heavy PDF pages from scanned pages. Text-heavy PDFs are parsed through a fast PyMuPDF route, while scanned or image-heavy PDFs are routed to the Docling path with OCR enabled. If the richer parsing path fails, the system falls back to PyMuPDF so that document ingestion can continue instead of failing completely.")
    add_para(doc, "After extraction, the text is cleaned to remove repeated headers, page numbers, broken line endings, and noisy whitespace. The `TextSplitter` then converts the content into parent and child chunks. Parent chunks preserve broader section context, while child chunks provide finer retrieval granularity. Each chunk stores metadata such as `doc_id`, `doc_name`, `chunk_id`, `chunk_index`, `chunk_level`, `page`, `h1`, `h2`, `h3`, `section_title`, and `parent_chunk_id`, which later supports source citations and chunk locator functions.")
    add_para(doc, "For informative PDF images, the system also supports asynchronous image-caption backfilling. Extracted page images are filtered by simple heuristics, passed to a vision-language model, and added back into the vector store as caption chunks. This allows diagrams or charts to contribute retrieval evidence even when the visual information is not fully represented in the raw text.")
    pipe = make_pipeline_diagram()
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run().add_picture(str(pipe), width=Inches(6.3))
    p = doc.add_paragraph("Figure 4.2 Document Processing and Question Answering Pipeline", style="Caption"); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    doc.add_heading("4.5 BM25 + LLM Pipeline Implementation", level=2)
    add_para(doc, "The keyword-oriented baseline in the final system is implemented through BM25 retrieval followed by LLM answer generation. The retrieval service builds or loads a cached BM25 index over stored chunks and tokenizes text with a regex-based tokenizer. In `keyword` mode, the system retrieves lexical matches, optionally reranks the candidates, formats them as evidence blocks, and sends them to the language model. This mode approximates the original BM25 + LLM baseline proposed in the SRD and remains useful for questions whose wording closely matches the source text.")
    doc.add_heading("4.6 RAG Pipeline Implementation", level=2)
    add_para(doc, "The main RAG pipeline extends the baseline with embedding-based semantic retrieval and hybrid fusion. In `vector` mode, the system converts the user question into an embedding and performs similarity search in the vector store. In `hybrid` mode, the system combines vector and BM25 results with Reciprocal Rank Fusion so that lexical and semantic signals can complement each other.")
    add_para(doc, "The retrieval stage is chunk-policy aware. It can prioritise child chunks, mix child and parent chunks, or run child-only retrieval. After first-stage retrieval, parent context may be injected back into the evidence set, and adjacent chunks from the same document may be merged when they are close enough in the original sequence. This improves answer grounding because the generator receives coherent local context instead of isolated fragment sentences.")
    add_para(doc, "Before generation, the system can apply a CrossEncoder reranker to reorder the retrieved chunks. The prompt builder then inserts evidence with source tags, language policy instructions, and dynamic answer-format hints. The answer can therefore adapt to question type while still remaining grounded in retrieved document content.")
    doc.add_heading("4.7 Dual-Model Orchestration Implementation", level=2)
    add_para(doc, "The original project idea compared a BM25 + LLM baseline with a RAG pipeline. In the completed implementation, this idea is generalised into an `all` mode that runs multiple retrieval configurations in parallel through a thread pool. The current chat route can execute `vector`, `keyword`, and `hybrid` modes side by side, collect all answers, and preserve their sources and metadata. This means the implemented system goes beyond a fixed two-model comparison and becomes a multi-mode orchestration framework while still preserving the benchmark-versus-RAG evaluation spirit of the SRD.")
    doc.add_heading("4.8 Answer Comparison and Selection Implementation", level=2)
    add_para(doc, "The answer comparison logic is implemented in `AnswerEvaluatorService`. For each answer, the service estimates retrieval confidence from the top evidence and computes answer quality using groundedness, correctness, completeness, clarity, answerability, claim coverage, unsupported claim rate, and semantic groundedness. The final score combines retrieval confidence and answer quality, then applies qualification thresholds before selecting the recommended mode.")
    add_para(doc, "This design is important because answer fluency alone is not treated as success. A response with weak evidence or many unsupported claims may still sound convincing, so the final selector gives higher priority to grounded and verifiable answers. The repository also includes a separate judge evaluator service that can use a trained CrossEncoder to estimate whether an answer is supported by the evidence.")
    doc.add_heading("4.9 Database / Vector Store Design", level=2)
    add_para(doc, "The structured data layer is implemented with SQLAlchemy models. `User` stores authentication data and ownership. `Knowledgebase` stores user-owned knowledge base metadata. `Document` tracks file path, file type, processing status, chunk count, and error information. `ChatSession` and `ChatMessage` persist conversation history and evidence metadata. `Settings` stores model and retrieval configuration so the runtime behaviour can be adjusted without modifying source code.")
    add_table(doc, ["Model", "Important Fields", "Purpose"], [
        ["User", "id, username, email, password_hash, is_active", "Authentication and ownership."],
        ["Knowledgebase", "id, user_id, name, description, chunk_size, chunk_overlap", "User-owned document collections."],
        ["Document", "id, kb_id, name, file_path, file_type, status, chunk_count", "Uploaded file tracking and processing status."],
        ["ChatSession", "id, user_id, kb_id, title", "Conversation container."],
        ["ChatMessage", "session_id, role, content, sources", "Conversation messages and evidence metadata."],
        ["Settings", "embedding_provider, llm_provider, retrieval_mode, top_k", "Global retrieval and model configuration."],
    ], [1.2, 2.6, 2.3])
    add_para(doc, "For vector retrieval, Chroma is the default local backend and Milvus is an optional scalable alternative. Because chunk IDs and metadata are stored together with embeddings, the system can later reconstruct page number, section path, and neighbouring chunk context for answer citations or debugging.")
    doc.add_heading("4.10 User Interface Implementation", level=2)
    add_para(doc, "The frontend provides pages for login, registration, password reset, knowledge base listing, knowledge base detail, document chunk viewing, chat, and settings. Chat responses are streamed through Server-Sent Events so that the interface can display partial output progressively. The document chunk locator API allows the user to jump from a source citation back to the original chunk location, including page number, chunk index, section path, and neighbouring context.")
    doc.add_heading("4.11 Implementation Strategy", level=2)
    add_para(doc, "The implementation strategy emphasises modularity and incremental verification. Route handlers remain thin, while business logic is moved into services. Retrieval, chunking, evaluation, and training workflows are each exposed through dedicated scripts and tests. This approach reduces coupling between the web application and the experimental pipeline and makes it easier to continue improving the project after the course submission.")
    doc.add_heading("4.12 System Output", level=2)
    add_para(doc, "The final system output is more than a plain answer string. For document processing, the user sees upload success, processing state, and document status. For question answering, the user receives the generated answer, ranked evidence snippets, score metadata, retrieval mode information, and in multi-mode execution a recommended answer mode. This richer output supports transparency and helps the user judge whether the answer should be trusted.")
    doc.add_heading("4.13 Summary", level=2)
    add_para(doc, "In summary, the final implementation delivers a full document-grounded question-answering workflow: file upload, parser routing, structured chunking, hybrid retrieval, reranking, generation, evaluation, and user-facing source inspection. The implementation also evolves the early SRD dual-model idea into a broader multi-mode comparison framework.")
    doc.add_page_break()


def chapter5(doc):
    doc.add_heading("Chapter 5: System Testing and Evaluation", level=1)
    doc.add_heading("5.1 Introduction", level=2)
    add_para(doc, "This chapter presents the testing and evaluation evidence for the completed system. The results are taken from the repository test suite and logged experiments, including retrieval-only evaluation, end-to-end answer evaluation, embedding training, and reranker training.")
    doc.add_heading("5.2 Testing Strategy", level=2)
    add_bullets(doc, [
        "Unit tests verify helper functions, dataset builders, answer evaluation logic, prompt language policy, retrieval defaults, and document upload behaviour.",
        "Retrieval-only evaluations compare vector, keyword, and hybrid retrieval using hit rate, recall, precision, MRR, and NDCG.",
        "End-to-end evaluations measure latency and answer quality from retrieval through generation.",
        "Training summaries record embedding and reranker performance on validation and test splits."
    ])
    doc.add_heading("5.3 Test Dataset / Data Source", level=2)
    add_para(doc, "The project contains several evaluation datasets, including `eval_dataset_v2.json`, `eval_dataset_ca942_fulltest.json`, `eval_dataset_ca942_5docs_advanced.json`, and multiple exported chunk files in the `exports/` directory. These datasets contain answerable and unanswerable questions, gold chunk IDs, and evidence annotations. They therefore support both retrieval-focused evaluation and full answer-quality evaluation against known source chunks.")
    doc.add_heading("5.4 Test Cases", level=2)
    add_para(doc, "Representative test cases in the repository cover parser routing, text cleaning, parent-child chunk policy, adjacent-context merge, source locator fields, async image-caption backfill, prompt language policy, answer evaluator thresholds, dataset builders, and retrieval defaults. This gives evidence that the completed system was not only implemented, but also checked at the component level.")
    doc.add_heading("5.5 Evaluation Metrics", level=2)
    add_para(doc, "The retrieval experiments use hit rate, recall, precision, Mean Reciprocal Rank (MRR), and Normalized Discounted Cumulative Gain (NDCG). End-to-end experiments add latency, claim recall, groundedness, correctness, and abstention accuracy for unanswerable questions. Embedding experiments use pairwise accuracy and positive-versus-negative similarity separation, while reranker experiments use validation and test F1 together with ranking-oriented metrics such as MRR@10 and NDCG@10.")
    doc.add_heading("5.6 Experimental Results", level=2)
    add_table(doc, ["Experiment", "Configuration", "Hit Rate", "Recall", "Precision", "MRR", "NDCG"], [
        ["v2 hybrid k5", "top_k=5, vector_threshold=0.2, keyword_threshold=0.5", "0.4118", "0.2255", "0.0824", "0.2274", "0.1706"],
        ["v2 keyword k10", "top_k=10, keyword_threshold=0.5", "0.6471", "0.4608", "0.1252", "0.3388", "0.3094"],
        ["v2 vector k10", "top_k=10, vector_threshold=0.15", "0.7059", "0.4902", "0.0765", "0.1717", "0.2244"],
        ["v2 hybrid k10 tuned", "top_k=10, vector_threshold=0.15, keyword_threshold=0.15", "0.7059", "0.5490", "0.0765", "0.3059", "0.3145"],
        ["ca942 hybrid fulltest", "top_k=5, hybrid retrieval", "0.2308", "0.2308", "0.0705", "0.1026", "0.1355"],
    ], [1.15, 2.15, .75, .75, .75, .65, .65], "Table 5.1 Retrieval Evaluation Results")
    add_para(doc, "The retrieval results show two consistent patterns. First, vector retrieval improves hit rate compared with pure BM25 on semantically phrased questions. Second, tuned hybrid retrieval keeps the same hit rate as vector retrieval on the v2 set while improving average recall, MRR, and NDCG. This supports the final decision to keep hybrid retrieval as the default strategy.")
    add_para(doc, "A separate CA942 full test set is more difficult. The logged hybrid full-test run produced hit rate 0.2308 and average MRR 0.1026, while the corresponding end-to-end answer evaluation produced average final score 48.0454 and abstention accuracy 1.0 on unanswerable questions. This shows that the project still faces a substantial retrieval challenge on harder data, even though the answer-quality and abstention components remain functional.")
    doc.add_heading("Embedding Training Results", level=3)
    add_para(doc, "Embedding training used staged triplet datasets generated from a larger parquet source. The same base embedding model and hyperparameters were used across stages to observe the effect of additional training data. Pairwise accuracy compares whether the model assigns higher similarity to positive passages than negative passages.")
    add_table(doc, ["Stage", "Train/Val/Test", "Loss", "Val Acc", "Test Acc", "Val Pos/Neg Sim", "Test Pos/Neg Sim"], [
        ["S0-mini", "1000/200/200", "0.345200", "0.8550", "0.8350", "0.6531 / 0.4436", "0.6431 / 0.4164"],
        ["S1", "5000/1000/1000", "0.322211", "0.8420", "0.8500", "0.6771 / 0.4466", "0.6782 / 0.4523"],
        ["S2", "20000/2000/2000", "0.325769", "0.8580", "0.8615", "0.6829 / 0.4551", "0.6777 / 0.4392"],
    ], [0.9, 1.2, .75, .75, .75, 1.25, 1.25], "Table 5.2 Embedding Training Results")
    doc.add_heading("Reranker Training Results", level=3)
    add_para(doc, "The reranker was trained in stages using CrossEncoder models and positive/negative query-passage pairs. The second stage continued from the first-stage model and improved binary relevance quality while maintaining very high ranking metrics.")
    add_table(doc, ["Run", "Base Model", "Val F1", "Test F1", "Val MRR@10", "Test MRR@10", "Val NDCG@10", "Test NDCG@10"], [
        ["report_stage1", "cross-encoder/ms-marco-MiniLM-L-6-v2", "0.9277", "0.9249", "0.9967", "0.9947", "0.9974", "0.9961"],
        ["report_stage2_fast", "exports/models/reranker_report_stage1", "0.9347", "0.9324", "0.9970", "0.9921", "0.9978", "0.9942"],
    ], [1.0, 1.6, .7, .7, .8, .8, .8, .8], "Table 5.3 Reranker Training Results")
    doc.add_heading("End-to-End Evaluation", level=3)
    add_para(doc, "End-to-end evaluation logs show the behaviour of the full pipeline under hybrid retrieval with reranking and LLM generation. On the `e2e_eval_6e149_v5_mnrl_promptfix_sample10` run, the system achieved hit rate 0.7, average recall 0.7, average MRR 0.525, average latency 4.372 seconds, and average final answer score 58.112. A later context-trim experiment reduced latency to 4.199 seconds but lowered retrieval hit rate to 0.6. This indicates a practical trade-off between faster inference and retrieval coverage.")
    doc.add_heading("5.7 Comparison Between BM25 + LLM and RAG", level=2)
    add_para(doc, "The comparison between the BM25-oriented baseline and the RAG-oriented configurations can be discussed at two levels. At the retrieval level, keyword mode achieved hit rate 0.6471 and MRR 0.3388 on the v2 set, showing strong lexical ranking when the question wording overlaps with the document. Vector mode improved hit rate to 0.7059 and recall to 0.4902, indicating better semantic matching. Hybrid RAG preserved the higher hit rate of vector retrieval while improving recall to 0.5490 and NDCG to 0.3145, which makes it the best overall retrieval setting among the logged v2 configurations.")
    add_para(doc, "At the system-design level, BM25 + LLM is simpler and more interpretable, but it is also more dependent on exact query wording. RAG with vector or hybrid retrieval is more robust to paraphrase and broader conceptual questions, although it requires more infrastructure such as embeddings, vector storage, threshold tuning, and optional reranking. For this reason, the final project keeps the BM25-style path as a useful benchmark while adopting hybrid RAG as the recommended production mode.")
    doc.add_heading("5.8 Discussion of Results", level=2)
    add_para(doc, "The results indicate that retrieval parameter tuning has a strong effect on system performance. Increasing top-k and lowering thresholds improved recall, while precision remained low because more candidates were retrieved. This is acceptable for a RAG system if reranking and answer evaluation can filter noisy evidence before generation. The reranker results are particularly strong, suggesting that CrossEncoder reranking is a valuable improvement path for the final system.")
    add_para(doc, "The answer evaluation logs also reveal important limitations. Some generated answers achieved complete claim recall but low groundedness or correctness because the retrieved context contained noise. This validates the need for transparent scoring and supports future work on stronger evidence filtering, better chunking, and improved answer selection thresholds.")
    doc.add_heading("5.9 Evidence That Requirements Are Met", level=2)
    add_table(doc, ["Requirement", "Verification Evidence"], [
        ["Document upload and processing", "API and service implementation plus document upload tests."],
        ["Knowledge base management", "Blueprint routes, service methods, database models, and ownership checks."],
        ["Retrieval modes", "RetrievalService implementation and retrieval evaluation logs."],
        ["Answer generation", "RAGService streaming generation with evidence context and language policy tests."],
        ["Evaluation", "AnswerEvaluatorService, JudgeEvaluatorService, run_eval_v2 scripts, and logged metrics."],
        ["Maintainability", "Separated blueprints, services, models, utilities, scripts, tests, and docs."],
    ], [2.0, 4.0])
    doc.add_heading("5.10 Summary of Findings", level=2)
    add_para(doc, "Overall, the testing evidence shows that the project achieves the main goals of a document-grounded question-answering system. Hybrid retrieval is the best default among the logged retrieval settings, reranker training is promising, and answer evaluation provides a useful transparency layer. At the same time, the harder full-test results confirm that retrieval quality remains the main bottleneck and should be the first target for future improvement.")
    doc.add_page_break()


def chapter6(doc):
    doc.add_heading("Chapter 6: SDG Alignment", level=1)
    doc.add_heading("6.1 Selected SDG Goals", level=2)
    add_para(doc, "This project mainly aligns with SDG 4: Quality Education and SDG 9: Industry, Innovation and Infrastructure. It also has indirect relevance to SDG 12: Responsible Consumption and Production because efficient document access can reduce duplicated effort and support better use of existing knowledge resources.")
    doc.add_heading("6.2 How the Project Supports the SDGs", level=2)
    add_para(doc, "The project supports SDG 4 because it helps students and researchers locate information in long academic or technical documents more efficiently. Instead of manually scanning the whole document, users can ask direct questions, inspect retrieved evidence, and trace the answer back to the original page or chunk. This promotes evidence-based learning rather than passive acceptance of a fluent but unsupported answer.")
    add_para(doc, "The project also supports SDG 9 because it demonstrates a practical AI information-access infrastructure. It integrates document ingestion, retrieval, vector databases, reranking, evaluation, and user-facing evidence inspection into a deployable web system. This is relevant to knowledge management in educational, technical, and organizational environments.")
    doc.add_heading("6.3 Impact of the System", level=2)
    add_para(doc, "The expected impact of the system is better access to existing knowledge resources. Faster access to document evidence can reduce duplicated reading effort, improve study efficiency, and help users compare answers more critically. The system also encourages more responsible AI use because source citations, chunk location metadata, and answer quality scores make it easier to identify uncertain or weakly supported responses.")
    doc.add_heading("6.4 Summary", level=2)
    add_para(doc, "In summary, the project aligns most strongly with SDG 4 and SDG 9 by improving access to knowledge and by demonstrating practical intelligent computing infrastructure. The transparency-oriented design also helps reduce the risk of over-trusting unsupported AI answers.")
    doc.add_page_break()


def chapter7(doc):
    doc.add_heading("Chapter 7: Conclusion and Future Work", level=1)
    doc.add_heading("7.1 Achievement of Objectives", level=2)
    add_table(doc, ["Objective", "Final Achievement"], [
        ["Robust document processing", "Completed with upload, parsing, cleaning, parent-child chunking, embedding, indexing, status tracking, and deletion."],
        ["Dual retrieval and generation", "Completed through BM25, vector, hybrid RRF, reranking, and RAG generation."],
        ["Evaluation framework", "Completed through retrieval metrics, answer quality scoring, training logs, and optional judge evaluation."],
        ["Transparent answer selection", "Completed through source metadata, confidence scores, answer quality metrics, and side-by-side mode support in the chat route."],
    ], [2.0, 4.0], "Table 7.1 Objective Achievement Summary")
    doc.add_heading("7.2 Project Contributions", level=2)
    add_bullets(doc, [
        "An end-to-end web-based document Q&A and knowledge base system.",
        "A modular Flask architecture with clear separation between routes, services, models, utilities, and training scripts.",
        "A parent-child chunking workflow that combines fine-grained retrieval with broader context support.",
        "A hybrid retrieval strategy combining BM25, vector search, RRF fusion, and CrossEncoder reranking.",
        "A transparent evaluation layer for groundedness, correctness, claim coverage, and answerability.",
        "Offline scripts and logs for embedding training, reranker training, judge training, and retrieval evaluation."
    ])
    doc.add_heading("7.3 Limitations", level=2)
    add_bullets(doc, [
        "The system focuses on extractable text and does not fully support OCR-based scanned documents.",
        "Retrieval quality still depends on chunking, embedding quality, parameter tuning, and dataset coverage.",
        "End-to-end answer quality can be affected by noisy retrieved context and LLM generation behaviour.",
        "The current evaluation datasets are useful but still limited compared with large-scale real-world document collections.",
        "External LLM and embedding providers may introduce cost, latency, or availability constraints."
    ])
    doc.add_heading("7.4 Future Work", level=2)
    add_bullets(doc, [
        "Add OCR support for scanned PDF pages and image-heavy documents.",
        "Improve chunking with layout-aware parsing for tables, figures, headings, and references.",
        "Expand the evaluation dataset with more domains, longer documents, and more unanswerable questions.",
        "Integrate the trained reranker and judge model more deeply into production answer selection.",
        "Add administrative dashboards for monitoring retrieval quality, latency, failed documents, and user feedback.",
        "Support multilingual evaluation and better Chinese-English mixed document handling."
    ])
    doc.add_heading("7.5 Final Conclusion", level=2)
    add_para(doc, "This project successfully developed an intelligent document question-answering and knowledge base system that converts uploaded documents into searchable evidence and uses retrieval-augmented generation to answer user questions. The system combines practical software engineering with intelligent computing methods, including BM25, vector embeddings, hybrid retrieval, reranking, LLM generation, and answer evaluation. Although there are still limitations in scanned document support, retrieval robustness, and large-scale evaluation, the final system provides a strong foundation for transparent, evidence-grounded document Q&A and future research improvement.")
    doc.add_page_break()


def references_appendices(doc):
    doc.add_heading("References", level=1)
    refs = [
        "Brown, T. B., Mann, B., Ryder, N., et al. (2020). Language Models are Few-Shot Learners. Advances in Neural Information Processing Systems.",
        "Gao, Y., Xiong, Y., Gao, X., et al. (2023). Retrieval-Augmented Generation for Large Language Models: A Survey. arXiv preprint.",
        "Johnson, J., Douze, M., & Jegou, H. (2019). Billion-scale similarity search with GPUs. IEEE Transactions on Big Data.",
        "Karpukhin, V., Oguz, B., Min, S., et al. (2020). Dense Passage Retrieval for Open-Domain Question Answering. EMNLP.",
        "Lewis, P., Perez, E., Piktus, A., et al. (2020). Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks. NeurIPS.",
        "Reimers, N., & Gurevych, I. (2019). Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks. EMNLP-IJCNLP.",
        "Robertson, S., & Zaragoza, H. (2009). The Probabilistic Relevance Framework: BM25 and Beyond. Foundations and Trends in Information Retrieval.",
        "Vaswani, A., Shazeer, N., Parmar, N., et al. (2017). Attention Is All You Need. NeurIPS.",
        "LangChain Documentation. (n.d.). LangChain Python Documentation.",
        "Chroma Documentation. (n.d.). Chroma Vector Database Documentation.",
        "Flask Documentation. (n.d.). Flask Web Development Framework Documentation.",
        "Sentence-Transformers Documentation. (n.d.). Sentence Transformers Python Framework Documentation.",
    ]
    for r in refs:
        add_para(doc, r)
    doc.add_page_break()

    doc.add_heading("Appendix A: Detailed Use Cases", level=1)
    add_table(doc, ["Use Case", "Precondition", "Postcondition", "Alternative Flow"], [
        ["Upload Document", "User is logged in and owns a knowledge base.", "Document record is created and processing starts.", "Unsupported file type or oversized file returns an error."],
        ["Ask Knowledge Base Question", "Knowledge base contains processed chunks.", "Answer, sources, and metadata are returned.", "If no evidence is found, system gives an insufficient-evidence response."],
        ["Delete Knowledge Base", "User owns the knowledge base.", "Database records, files, vector entries, and BM25 cache are removed.", "Deletion continues best-effort if vector cleanup fails."],
    ], [1.4, 1.5, 1.6, 1.8])
    doc.add_heading("Appendix B: Main API Endpoints", level=1)
    add_table(doc, ["Endpoint", "Method", "Purpose"], [
        ["/api/v1/kb", "POST", "Create a knowledge base."],
        ["/api/v1/kb/<kb_id>", "PUT/DELETE", "Update or delete a knowledge base."],
        ["/api/v1/knowledgebases/<kb_id>/documents", "POST", "Upload one or more documents."],
        ["/api/v1/documents/<doc_id>/process", "POST", "Start document processing."],
        ["/api/v1/documents/<doc_id>/status", "GET", "Check document processing status."],
        ["/api/v1/knowledgebases/<kb_id>/chat", "POST", "Ask a RAG question."],
        ["/api/v1/settings", "GET/PUT", "Read or update model and retrieval settings."],
    ], [2.4, .8, 2.8])
    doc.add_heading("Appendix C: Testing Assets", level=1)
    add_para(doc, "The project includes unit tests for answer evaluation, dataset generation, embedding training helpers, judge dataset construction, judge evaluation, language policy, retrieval defaults, run_eval lazy imports, cleaning embedding triplets, and multi-file document upload. The current local environment used for report generation did not have pytest installed, so the tests were identified from the repository rather than re-executed during this document build.")
    doc.add_heading("Appendix D: Key Configuration Defaults", level=1)
    add_table(doc, ["Setting", "Default"], [
        ["Allowed document extensions", "pdf, docx, txt, md"],
        ["Default vector database", "Chroma"],
        ["Default retrieval mode", "hybrid"],
        ["Default top_k", "15"],
        ["Default vector threshold", "0.05"],
        ["Default keyword threshold", "0.5"],
        ["Default vector weight", "0.3"],
        ["Default LLM provider", "DeepSeek-compatible provider"],
        ["Default embedding provider", "HuggingFace sentence-transformers"],
    ], [2.4, 3.2])


def build():
    doc = Document()
    set_styles(doc)
    add_section_header_footer(doc)
    cover(doc)
    front_matter(doc)
    chapter1(doc)
    chapter2(doc)
    chapter3(doc)
    chapter4(doc)
    chapter5(doc)
    chapter6(doc)
    chapter7(doc)
    references_appendices(doc)
    doc.save(OUT)
    print(OUT)

if __name__ == "__main__":
    build()
