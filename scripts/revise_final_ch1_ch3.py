from __future__ import annotations

from copy import deepcopy
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.shared import Inches, Pt

SOURCE = Path('/Users/sherlock/Downloads/Final.docx')
OUTPUT = Path('/Users/sherlock/Desktop/RAG/smart_rag_v4_settings/Final_revised_ch1_ch3.docx')


def norm(text: str) -> str:
    return ' '.join((text or '').split())


def find_paragraph(doc: Document, text: str):
    for p in doc.paragraphs:
        if norm(p.text) == text:
            return p
    raise ValueError(f'paragraph not found: {text}')


def paragraph(text: str, style: str | None = None):
    p = TEMP.add_paragraph(style=style)
    p.add_run(text)
    p.paragraph_format.space_after = Pt(6)
    return p


def bullets(items: list[str]):
    for item in items:
        p = TEMP.add_paragraph(style='List Bullet')
        p.add_run(item)


def numbers(items: list[str]):
    for item in items:
        p = TEMP.add_paragraph(style='List Number')
        p.add_run(item)


def caption(text: str):
    p = TEMP.add_paragraph(text)
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    if p.runs:
        p.runs[0].italic = True
        p.runs[0].font.size = Pt(9)
    return p


def set_cell(cell, text: str, bold: bool = False):
    cell.text = ''
    p = cell.paragraphs[0]
    p.paragraph_format.space_after = Pt(0)
    r = p.add_run(text)
    r.bold = bold
    r.font.size = Pt(9)
    cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER


def table(headers: list[str], rows: list[list[str]], widths: list[float] | None = None):
    t = TEMP.add_table(rows=1, cols=len(headers))
    t.style = 'Table Grid'
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = True
    for i, h in enumerate(headers):
        set_cell(t.rows[0].cells[i], h, bold=True)
        if widths:
            t.rows[0].cells[i].width = Inches(widths[i])
    for row in rows:
        cells = t.add_row().cells
        for i, value in enumerate(row):
            set_cell(cells[i], value)
            if widths:
                cells[i].width = Inches(widths[i])
    TEMP.add_paragraph()
    return t


def page_break():
    TEMP.add_page_break()


def build_revised_chapters():
    global TEMP
    TEMP = Document()

    # Chapter 1
    TEMP.add_heading('Chapter 1: Introduction', level=1)
    TEMP.add_heading('1.1 Project Background', level=2)
    paragraph('Digital information is growing rapidly in academic, business, and professional environments. Students, researchers, and professionals often need to locate specific information in long documents such as research papers, technical reports, user manuals, and institutional files. Manual reading is time-consuming, and keyword search alone is often insufficient when users express their information needs in natural language.')
    paragraph('Traditional search systems mainly rely on lexical matching. They are effective when the user query contains the same terms as the document, but they may fail when the user uses synonyms, paraphrases, or broader conceptual descriptions. For example, a document may discuss information retrieval, while the user asks how to find relevant content. A pure keyword method may miss the most useful evidence because it does not understand semantic similarity.')
    paragraph('Recent advances in natural language processing and large language models (LLMs) make it possible to generate fluent answers from user questions. However, when LLMs answer without document-grounded evidence, they may produce statements that sound correct but are not supported by the uploaded source materials. This problem, commonly called hallucination, is a major concern for academic and professional document question answering.')
    paragraph('Retrieval-Augmented Generation (RAG) addresses this limitation by combining retrieval with generation. Instead of relying only on the internal knowledge of the LLM, a RAG system first retrieves relevant document chunks and then generates an answer based on the retrieved evidence. This improves factual grounding and makes answers more traceable to their source documents.')
    paragraph('This project develops an intelligent document question-answering and knowledge base system. The final system supports document upload, text extraction, cleaning, parent-child chunking, embedding generation, BM25 keyword retrieval, semantic vector retrieval, hybrid retrieval with Reciprocal Rank Fusion (RRF), optional CrossEncoder reranking, LLM-based answer generation, answer evaluation, and source/scores display. The system is implemented with Flask, LangChain, SQLAlchemy, MySQL, Chroma/Milvus, local or MinIO storage, HuggingFace embeddings, BM25, CrossEncoder reranking, and DeepSeek/OpenAI/Ollama-compatible LLM providers.')

    TEMP.add_heading('1.2 Problem Statement', level=2)
    paragraph('Although document question-answering systems have improved significantly, several practical problems remain. These problems motivated the design and implementation of the final system.')
    TEMP.add_heading('1.2.1 Lack of an End-to-End Document Processing Workflow', level=3)
    paragraph('Many existing tools support only one part of the document search process. Some tools allow users to upload files, while others provide basic keyword search or general chat. They often do not provide a complete workflow from file upload to document parsing, chunking, indexing, retrieval, grounded answer generation, and answer verification.')
    paragraph('In this project, the problem is addressed by implementing an end-to-end document processing workflow. Uploaded PDF, DOCX, TXT, and MD files are stored, parsed, cleaned, split into parent and child chunks, embedded, indexed, and tracked with document status metadata. This converts unstructured documents into reusable knowledge base content.')
    TEMP.add_heading('1.2.2 Limitation of Single-Method Retrieval Systems', level=3)
    paragraph('A single retrieval method is not reliable for every question. BM25 performs well when query terms appear directly in the document, but it is weaker for semantic paraphrases. Vector retrieval captures meaning beyond exact words, but it depends on embedding quality and may retrieve semantically similar but contextually noisy chunks.')
    paragraph('The final system therefore uses a multi-mode retrieval architecture. It supports BM25 keyword retrieval, semantic vector retrieval, hybrid retrieval with RRF, and optional CrossEncoder reranking. This design allows lexical and semantic signals to complement each other and improves the chance of retrieving useful evidence.')
    TEMP.add_heading('1.2.3 Lack of a Systematic Evaluation and Enhancement Framework', level=3)
    paragraph('Many document-based question-answering systems return a generated answer without explaining whether the answer is accurate, complete, or supported by the retrieved evidence. Without evaluation metrics, it is difficult to compare retrieval settings, identify failure modes, or improve the system systematically.')
    paragraph('This project addresses the problem by adding retrieval evaluation, answer quality scoring, embedding training records, reranker training records, and an optional CrossEncoder judge evaluator. Metrics such as hit rate, recall, precision, MRR, NDCG, groundedness, correctness, claim coverage, latency, and abstention behaviour provide a stronger basis for analysis and improvement.')
    TEMP.add_heading('1.2.4 Limited Transparency in Answer Selection', level=3)
    paragraph('Many AI-based question-answering systems only show one final answer. Users often cannot inspect the retrieved evidence, compare alternative retrieval modes, or understand why one answer is considered more reliable. This reduces trust, especially in academic or professional contexts where claims should be verifiable.')
    paragraph('The final system improves transparency by keeping source metadata, retrieval scores, rerank scores, answer evaluation scores, and cited source chunks. Instead of overclaiming that the answer is always correct, the system selects or recommends the better-supported answer based on predefined scoring signals and allows users to review the underlying evidence.')

    TEMP.add_heading('1.3 Motivation', level=2)
    paragraph('The main motivation of this project is to help users interact with long documents more efficiently and reliably. Students, researchers, and professionals often spend significant time searching through reports, manuals, academic papers, and technical files. A document question-answering system can reduce this effort by allowing users to ask natural language questions and receive answers grounded in uploaded content.')
    paragraph('Another motivation is to make AI-assisted knowledge access more transparent. General LLM responses can be fluent, but users still need evidence to trust important answers. By combining retrieval, reranking, generation, and evaluation, the system provides not only a final answer but also evidence and quality signals that support user verification.')
    paragraph('The project is also motivated by experimental comparison. The implementation includes keyword retrieval, vector retrieval, hybrid retrieval, embedding training, reranker training, and evaluation scripts. These components allow the system to be improved through measurable experiments rather than manual judgement alone.')

    TEMP.add_heading('1.4 Project Objectives', level=2)
    paragraph('The main objective of this project is to develop an intelligent document question-answering and knowledge base system that allows users to upload documents, manage knowledge bases, ask natural language questions, and receive answers grounded in retrieved evidence.')
    paragraph('The specific objectives are as follows:')
    numbers([
        'To construct a robust document processing workflow that supports PDF, DOCX, TXT, and MD files, including parsing, cleaning, parent-child chunking, embedding generation, indexing, and status tracking.',
        'To implement knowledge base, user, settings, and chat session management so that users can organize documents, maintain conversations, and configure model/retrieval behaviour.',
        'To develop lexical, vector, and hybrid retrieval with RAG-based answer generation, including BM25 keyword search, semantic vector search, RRF fusion, and optional CrossEncoder reranking.',
        'To design answer evaluation and evidence transparency mechanisms that expose retrieved sources, citation metadata, answer quality scores, and better-supported answer recommendations.',
        'To build an offline evaluation and training framework for retrieval experiments, embedding training, reranker training, judge/evaluator support, and reportable performance analysis.',
    ])

    TEMP.add_heading('1.5 Achievement of Objectives', level=2)
    paragraph('Table 1.1 summarizes how the project objectives were achieved in the final system.')
    caption('Table 1.1: Achievement of Objectives')
    table(['Objective', 'Achievement in Final System'], [
        ['Document processing workflow', 'The system supports PDF, DOCX, TXT, and MD upload; local/MinIO storage; pdfplumber/docx2txt/text parsing; text cleaning; parent-child chunking; embedding generation; Chroma/Milvus indexing; and document status tracking.'],
        ['Knowledge base and user/session management', 'The system includes user authentication, password reset support, knowledge base CRUD, document CRUD, chat sessions, chat messages, settings management, MySQL models, and ownership-aware service layers.'],
        ['Lexical/vector/hybrid retrieval and RAG answering', 'The system implements BM25 keyword retrieval with cache support, semantic vector retrieval, hybrid RRF fusion, configurable retrieval parameters, optional CrossEncoder reranking, and LLM-based grounded answer generation.'],
        ['Answer evaluation and evidence transparency', 'The system stores retrieved sources and computes retrieval confidence, groundedness, correctness, completeness, claim coverage, unsupported claim rate, answerability, and final quality scores.'],
        ['Offline evaluation and training framework', 'The project includes scripts and tests for retrieval evaluation, embedding triplet generation/training, reranker training, judge dataset construction, judge evaluation, and logged performance summaries.'],
    ], [2.2, 4.1])

    TEMP.add_heading('1.6 Project Scope', level=2)
    paragraph('The scope of this project focuses on a web-based intelligent document question-answering and knowledge base system. The system processes user-uploaded text-based documents and generates answers based on retrieved evidence from those documents.')
    paragraph('The project scope includes the following items:')
    bullets([
        'Support for PDF, DOCX, TXT, and MD document formats, with a maximum upload size of 100 MB.',
        'User authentication, password reset workflow, session-based access, and user-owned knowledge bases.',
        'Knowledge base creation, update, listing, deletion, cover image handling, and document management.',
        'File storage through local storage or MinIO, and structured data storage through MySQL.',
        'Text extraction, cleaning, parent-child chunking, metadata storage, embedding generation, and indexing.',
        'Vector database support through Chroma by default and Milvus as an optional deployment backend.',
        'BM25 keyword retrieval, vector retrieval, hybrid retrieval with RRF, and optional reranking.',
        'LLM-based answer generation using DeepSeek, OpenAI-compatible, or Ollama-compatible providers.',
        'Answer evaluation, source citation, score display, and offline retrieval/training evaluation scripts.',
    ])
    paragraph('The project also has the following limitations:')
    bullets([
        'The system mainly focuses on extractable text and does not fully support OCR-based scanned documents.',
        'Complex tables, images, charts, and layout-heavy documents are not the primary focus of this project.',
        'The quality of answers depends on document extraction quality, chunking, retrieval quality, and LLM behaviour.',
        'The system is not intended to replace expert judgement in high-risk legal, medical, financial, or safety-critical fields.',
        'The evaluation datasets are limited to selected documents and test questions available in the project workspace.',
    ])

    TEMP.add_heading('1.7 Final System Overview', level=2)
    paragraph('The final system is an intelligent document question-answering and knowledge base platform. Users register or log in, create knowledge bases, upload documents, ask questions, and review generated answers with source evidence. The backend is organized into Flask blueprints, service classes, SQLAlchemy models, utility modules, and evaluation/training scripts.')
    paragraph('The document processing flow is: upload -> store file -> parse text -> clean text -> parent-child chunking -> generate embeddings -> write chunks to Chroma/Milvus -> build or cache BM25 index -> retrieve candidate chunks -> rerank when enabled -> generate LLM answer -> evaluate answer -> display answer, sources, and scores.')
    paragraph('The default retrieval mode is hybrid. This means the system can combine semantic vector results and BM25 keyword results through RRF. The default top_k setting is 15, the default vector threshold is 0.05, the default keyword threshold is 0.5, and the default vector weight is 0.3. These settings can be changed through the settings service or configuration.')

    TEMP.add_heading('1.8 Significance of the Project', level=2)
    paragraph('This project is significant because it turns static documents into interactive knowledge sources. Users can ask questions naturally and obtain evidence-based answers rather than manually searching through long files. This is useful for students, researchers, and professionals who need to retrieve information from academic and technical documents.')
    paragraph('From the intelligent computing perspective, the project integrates NLP, information retrieval, embedding models, vector databases, hybrid retrieval, reranking, RAG, LLM generation, and answer evaluation. The system is also transparent because it exposes sources and scores instead of only returning an unsupported final answer.')

    TEMP.add_heading('1.9 Organization of the Report', level=2)
    paragraph('The remaining part of this report is organized as follows.')
    paragraph('Chapter 2 provides the background and related work, including traditional search, document question answering, BM25, embeddings, vector databases, RAG, hybrid retrieval, reranking, and answer evaluation.')
    paragraph('Chapter 3 presents the system requirements, including project scope, system capabilities, functional and non-functional requirements, use cases, traceability, and project planning summary.')
    paragraph('Chapter 4 explains system design and implementation, including architecture, modules, document processing, retrieval, reranking, answer evaluation, data storage, user interface, and deployment strategy.')
    paragraph('Chapter 5 covers system testing and evaluation, including test strategy, datasets, retrieval metrics, answer quality metrics, embedding training results, reranker training results, and requirement verification.')
    paragraph('Chapter 6 discusses the project alignment with sustainable development goals, especially quality education and innovation infrastructure. Chapter 7 concludes the report with achievements, contributions, limitations, and future work.')
    page_break()

    # Chapter 2
    TEMP.add_heading('Chapter 2: Background and Related Work', level=1)
    TEMP.add_heading('2.1 Introduction', level=2)
    paragraph('This chapter reviews systems, methods, algorithms, and technologies related to intelligent document question answering and knowledge base systems. The final project combines document processing, keyword retrieval, semantic retrieval, vector databases, hybrid retrieval, reranking, RAG, LLM answer generation, and answer evaluation. Therefore, the literature review focuses on why each method is useful and how it supports the final design.')
    paragraph('The chapter first discusses existing systems and similar solutions. It then explains the major methods used in the project, including BM25, Sentence-BERT style embeddings, Chroma/Milvus vector databases, RAG, RRF hybrid retrieval, CrossEncoder reranking, and groundedness evaluation. Finally, it compares these methods and relates them to the final system.')

    TEMP.add_heading('2.2 Existing Systems and Similar Solutions', level=2)
    paragraph('Document search and question-answering systems have evolved from traditional keyword search tools to more advanced AI-assisted systems. Existing solutions can be grouped into traditional search systems, document question-answering systems, general-purpose AI chatbots, RAG systems, and knowledge base management platforms.')
    TEMP.add_heading('2.2.1 Traditional Search Systems', level=3)
    paragraph('Traditional search systems mainly rely on lexical matching. Algorithms such as TF-IDF and BM25 rank documents or passages according to query term occurrence, term frequency, inverse document frequency, and document length normalization. These systems are fast and interpretable, but they require the user query to share words with the target content.')
    TEMP.add_heading('2.2.2 Document Question-Answering Systems', level=3)
    paragraph('Document question-answering systems allow users to ask questions about specific documents. Earlier systems often extracted answer spans directly from the text, while modern systems combine retrieval and generation. The main challenge is grounding: generated answers must be supported by the source document rather than by model memory alone.')
    TEMP.add_heading('2.2.3 General-Purpose AI Chatbots', level=3)
    paragraph('General-purpose AI chatbots can produce fluent and useful responses, but they are not always suitable for document-specific tasks unless they can access the uploaded documents. Without retrieval, an LLM may answer from general knowledge or hallucinate. This limitation motivates the retrieval-grounded approach used in this project.')
    TEMP.add_heading('2.2.4 Retrieval-Augmented Generation Systems', level=3)
    paragraph('RAG systems retrieve relevant evidence before generating an answer. This makes them suitable for long documents because only the most relevant chunks need to be passed to the LLM. However, RAG performance depends strongly on retrieval quality, chunking, embedding models, and the ability to filter noisy evidence.')
    TEMP.add_heading('2.2.5 Knowledge Base Management Systems', level=3)
    paragraph('Knowledge base systems organize documents, metadata, user ownership, and retrieval indexes. In this project, knowledge bases allow users to group documents, configure chunk sizes and overlaps, manage uploaded files, and maintain conversations tied to specific document collections. This makes the system more practical than a one-off file question-answering script.')

    TEMP.add_heading('2.3 Existing Methods / Algorithms / Models', level=2)
    TEMP.add_heading('2.3.1 BM25', level=3)
    paragraph('BM25 is a widely used ranking function in information retrieval. It is based on lexical matching and ranks text chunks according to term frequency, inverse document frequency, and document length normalization. BM25 is useful when the user query contains terms that appear directly in the document.')
    paragraph('In the final system, BM25 is used as the keyword retrieval method. The implementation builds a keyword corpus from vector store chunks, tokenizes English text with a regex-based tokenizer, caches BM25 indexes, normalizes scores, and returns ranked chunks for answer generation or hybrid fusion.')
    TEMP.add_heading('2.3.2 Sentence-BERT and Embedding Models', level=3)
    paragraph('Sentence-BERT style embedding models represent sentences and paragraphs as dense vectors. This allows the system to compare query and document chunk meaning even when their surface words differ. Embedding quality is important because poor embeddings can retrieve semantically weak or unrelated evidence.')
    paragraph('The project uses HuggingFace embedding support through LangChain and sentence-transformers. It also includes embedding training scripts, staged triplet datasets, and training summaries that report validation and test pairwise accuracy.')
    TEMP.add_heading('2.3.3 Vector Databases: Chroma and Milvus', level=3)
    paragraph('Vector databases store embedding vectors and support similarity search. Chroma is useful for local persistent vector storage, while Milvus provides an optional scalable deployment path. The final system supports both through a vector database factory and uses Chroma as the default backend.')
    TEMP.add_heading('2.3.4 Retrieval-Augmented Generation', level=3)
    paragraph('RAG combines retrieval and generation. The retriever selects relevant document chunks, and the generator produces an answer based on those chunks. In this project, retrieved chunks are formatted as source-tagged evidence blocks so that the LLM can generate grounded answers with citations.')
    TEMP.add_heading('2.3.5 Large Language Models for Answer Generation', level=3)
    paragraph('LLMs are used to generate natural language answers after evidence retrieval. The project supports DeepSeek, OpenAI-compatible, and Ollama-compatible providers. The prompt instructs the LLM to use only retrieved evidence, cite sources, match the user question language, and state insufficient evidence when the retrieved content cannot support an answer.')
    TEMP.add_heading('2.3.6 Hybrid Retrieval and Reciprocal Rank Fusion', level=3)
    paragraph('Hybrid retrieval combines lexical and semantic retrieval. Reciprocal Rank Fusion (RRF) merges ranked lists from different retrievers without requiring their raw scores to be directly comparable. In this system, RRF combines BM25 keyword results and vector retrieval results using configurable vector and keyword weights.')
    TEMP.add_heading('2.3.7 CrossEncoder Reranking', level=3)
    paragraph('A CrossEncoder reranker scores a query and candidate chunk jointly, which often provides more precise relevance ordering than first-stage retrieval alone. The project includes a local CrossEncoder reranker and training logs showing staged reranker performance. Reranking is optional because it improves quality but adds computational cost.')
    TEMP.add_heading('2.3.8 Answer Groundedness and Faithfulness Evaluation', level=3)
    paragraph('Answer evaluation checks whether generated claims are supported by retrieved evidence. The project evaluator calculates retrieval confidence, groundedness, correctness, completeness, clarity, answerability, claim coverage, unsupported claim rate, semantic groundedness, and final score. A separate judge evaluator can use a trained CrossEncoder to score answer support against evidence.')
    TEMP.add_heading('2.3.9 Multi-Mode Retrieval and Answer Evaluation Architecture', level=3)
    paragraph('The final system is not limited to two fixed pipelines. It is better described as a multi-mode retrieval and answer evaluation architecture. It supports vector, keyword, hybrid, and agentic-style retrieval profiles, then uses evidence formatting, LLM generation, reranking, and evaluation to produce and assess document-grounded answers.')

    TEMP.add_heading('2.4 Comparison of Existing Methods', level=2)
    paragraph('Table 2.1 compares the main methods and explains their relevance to the final project.')
    caption('Table 2.1: Comparison of Existing Methods')
    table(['Method', 'Main Function', 'Strengths', 'Weaknesses', 'Relevance to This Project'], [
        ['Keyword Search', 'Finds text based on exact words', 'Fast and simple', 'Weak semantic understanding', 'Basic lexical search idea behind BM25 retrieval'],
        ['BM25', 'Ranks chunks using term relevance', 'Efficient and strong for exact terms', 'Weak with paraphrases', 'Keyword retrieval component and baseline signal'],
        ['Embeddings', 'Converts text into semantic vectors', 'Captures meaning beyond keywords', 'Depends on model quality', 'Represents document chunks and queries'],
        ['Vector Database', 'Stores and retrieves embeddings', 'Efficient semantic search', 'Needs indexing/storage management', 'Chroma default and Milvus optional backend'],
        ['RAG', 'Retrieves evidence before generation', 'Improves grounding and traceability', 'Depends on retrieval quality', 'Main document-grounded answer generation approach'],
        ['Hybrid RRF', 'Fuses ranked lexical and vector results', 'Balances exact and semantic evidence', 'Requires parameter tuning', 'Default retrieval strategy in the final system'],
        ['CrossEncoder Reranker', 'Reranks query-chunk pairs', 'Improves candidate ordering', 'Adds computation cost', 'Optional reranking layer and trained report component'],
        ['Answer Evaluator / Judge', 'Scores support and answer quality', 'Improves transparency and analysis', 'Metrics may still be approximate', 'Used for answer scoring, failure analysis, and offline evaluation'],
    ], [1.1, 1.25, 1.25, 1.25, 1.55])

    TEMP.add_heading('2.5 Strengths and Weaknesses of Existing Work', level=2)
    TEMP.add_heading('2.5.1 Strengths of Existing Work', level=3)
    paragraph('Existing retrieval and RAG methods provide strong building blocks for document question answering. BM25 is efficient and interpretable. Vector retrieval supports semantic matching. RAG grounds generation in retrieved evidence. Reranking improves relevance ordering. Evaluation frameworks help identify retrieval misses, context noise, and unsupported claims.')
    TEMP.add_heading('2.5.2 Weaknesses of Existing Work', level=3)
    paragraph('Existing systems still face weaknesses. Keyword search cannot understand meaning beyond exact terms. Vector retrieval may return noisy or semantically broad chunks. LLMs may hallucinate if evidence is weak. Many systems do not expose evaluation scores or source-level evidence. These weaknesses explain why the final project combines retrieval modes, reranking, and answer evaluation rather than relying on a single method.')

    TEMP.add_heading('2.6 Relationship Between Existing Work and the Final System', level=2)
    paragraph('The final system applies the strengths of existing methods while addressing their limitations. BM25 handles exact term matching. Vector retrieval handles semantic matching. RRF combines both result lists. CrossEncoder reranking improves candidate quality. RAG uses the retrieved evidence for answer generation. The evaluator and judge components increase transparency by scoring answer support.')
    paragraph('This relationship shows that the project is not only a basic chatbot or file upload tool. It is an integrated document-grounded knowledge base system with retrieval, generation, evaluation, and training support.')
    TEMP.add_heading('2.7 Summary', level=2)
    paragraph('This chapter reviewed the key methods and related systems behind the project. The review supports the final design choice: an end-to-end knowledge base system that combines document processing, BM25, vector search, hybrid RRF, reranking, RAG, LLM generation, and answer evaluation.')
    page_break()

    # Chapter 3
    TEMP.add_heading('Chapter 3: System Requirements', level=1)
    TEMP.add_heading('3.1 Introduction', level=2)
    paragraph('This chapter presents the requirements of the Intelligent Document Q&A and Knowledge Base System. The requirements are based on the final implemented project and cover scope, capabilities, functional requirements, non-functional requirements, use cases, traceability, and project planning summary.')

    TEMP.add_heading('3.2 Project Scope', level=2)
    paragraph('The system scope includes a web application for authenticated users to create knowledge bases, upload documents, process text, ask knowledge-base questions, view answers and sources, manage chat sessions, and configure retrieval/model settings. The system also includes offline scripts for retrieval evaluation, embedding training, reranker training, judge dataset construction, and answer support evaluation.')
    paragraph('The system uses Flask and LangChain for the application and AI workflow, SQLAlchemy and MySQL for relational data, local storage or MinIO for uploaded files, Chroma by default or Milvus optionally for vector storage, BM25 for lexical retrieval, HuggingFace embeddings for semantic retrieval, CrossEncoder reranking, and LLM providers compatible with DeepSeek, OpenAI, or Ollama.')

    TEMP.add_heading('3.3 System Capabilities', level=2)
    TEMP.add_heading('3.3.1 Document Processing Capability', level=3)
    paragraph('The system can upload PDF, DOCX, TXT, and MD documents, store the original file, extract readable text, clean extracted content, split text into parent-child chunks, attach metadata, generate embeddings, and index chunks for retrieval. Document status values such as pending, processing, completed, and failed allow users and developers to track processing results.')
    TEMP.add_heading('3.3.2 Personalized Knowledge Base Capability', level=3)
    paragraph('Users can create, update, list, view, and delete knowledge bases. Each knowledge base can store its own documents, chunk settings, description, and optional cover image. Knowledge base ownership ensures that users manage their own document collections.')
    TEMP.add_heading('3.3.3 User, Session, and Settings Management Capability', level=3)
    paragraph('The system supports registration, login, logout, password reset, chat sessions, chat messages, and configurable model/retrieval settings. Settings include LLM provider, embedding provider, retrieval mode, vector threshold, keyword threshold, vector weight, top_k, and agentic confidence options.')
    TEMP.add_heading('3.3.4 Natural Language Question-Answering Capability', level=3)
    paragraph('Users can ask natural language questions against a selected knowledge base. The system retrieves relevant chunks, builds a source-tagged prompt, generates an answer with the configured LLM, and returns answer text with sources and metadata.')
    TEMP.add_heading('3.3.5 Multi-Mode Retrieval and Generation Capability', level=3)
    paragraph('The system supports vector retrieval, keyword retrieval, hybrid retrieval, and agentic-style retrieval profiles. Hybrid retrieval uses RRF to combine BM25 and vector results. CrossEncoder reranking can reorder retrieved chunks before generation.')
    TEMP.add_heading('3.3.6 Evaluation and Training Capability', level=3)
    paragraph('The system includes answer scoring, retrieval evaluation scripts, embedding training scripts, reranker training scripts, judge dataset builders, and judge evaluator helpers. These components support measurable improvement and provide evidence for the final report.')
    TEMP.add_heading('3.3.7 Evidence Transparency Capability', level=3)
    paragraph('The system can display or store retrieved evidence, source labels, chunk IDs, retrieval scores, rerank scores, and answer quality scores. This helps users verify generated answers and understand why a response is considered better supported.')

    TEMP.add_heading('3.4 System Limitations', level=2)
    bullets([
        'The system is optimized for extractable text documents and does not fully handle scanned documents without OCR.',
        'Complex document layouts, figures, charts, and tables may not be represented perfectly after text extraction.',
        'Answer quality depends on document extraction, chunking, retrieval settings, reranking, and LLM behaviour.',
        'External LLM providers require valid configuration and may introduce latency, cost, or availability constraints.',
        'The evaluation results are based on selected datasets and may not represent every possible real-world document domain.',
    ])

    TEMP.add_heading('3.5 Functional Requirements', level=2)
    caption('Table 3.1: Functional Requirements')
    table(['Requirement ID', 'Functional Requirement', 'Description'], [
        ['FR1', 'User Authentication', 'The system shall allow users to register, log in, log out, and reset passwords.'],
        ['FR2', 'Knowledge Base Management', 'The system shall allow users to create, view, update, list, and delete knowledge bases.'],
        ['FR3', 'Document Upload', 'The system shall allow users to upload PDF, DOCX, TXT, and MD documents, including multi-file upload.'],
        ['FR4', 'Document Processing', 'The system shall extract, clean, chunk, embed, index, and track document status.'],
        ['FR5', 'Chunk and Metadata Storage', 'The system shall store chunk IDs, document IDs, file names, chunk levels, parent IDs, and source metadata.'],
        ['FR6', 'Chat Session Management', 'The system shall allow users to create, list, view, and delete chat sessions and messages.'],
        ['FR7', 'Question Input', 'The system shall allow users to submit natural language questions against selected knowledge bases.'],
        ['FR8', 'Keyword Retrieval', 'The system shall retrieve relevant chunks using BM25 keyword ranking and cache keyword indexes when possible.'],
        ['FR9', 'Vector Retrieval', 'The system shall retrieve semantically relevant chunks using embeddings and vector database similarity search.'],
        ['FR10', 'Hybrid Retrieval', 'The system shall combine keyword and vector results using RRF and configurable retrieval weights.'],
        ['FR11', 'Reranking', 'The system shall optionally rerank retrieved chunks using a CrossEncoder reranker.'],
        ['FR12', 'LLM Answer Generation', 'The system shall generate answers using retrieved evidence as LLM context.'],
        ['FR13', 'Answer Evaluation', 'The system shall compute answer quality and evidence support scores.'],
        ['FR14', 'Evidence Display', 'The system shall display or store answer sources, chunk metadata, and retrieval/evaluation scores.'],
        ['FR15', 'Settings Management', 'The system shall allow configurable LLM, embedding, retrieval mode, thresholds, weights, and top_k settings.'],
        ['FR16', 'Offline Evaluation and Training', 'The system shall provide scripts and logs for retrieval evaluation, embedding training, reranker training, and judge evaluation.'],
    ], [0.75, 1.55, 4.0])

    TEMP.add_heading('3.6 Detailed Functional Requirements', level=2)
    TEMP.add_heading('3.6.1 User Authentication and Access Control', level=3)
    paragraph('The system shall provide user registration, login, logout, and password reset. User passwords shall be stored as hashes, and user-owned entities such as knowledge bases, documents, sessions, and messages shall be protected from unauthorized access.')
    paragraph('Acceptance criteria: users can register and log in; password reset requests can be created; users cannot access another user\'s private knowledge base content through normal routes.')
    TEMP.add_heading('3.6.2 Knowledge Base Management', level=3)
    paragraph('The system shall allow users to create, list, update, view, and delete knowledge bases. A knowledge base can include a name, description, chunk size, chunk overlap, optional cover image, documents, and associated vector store entries.')
    paragraph('Acceptance criteria: a user can create a knowledge base; duplicate names for the same user are rejected; deleting a knowledge base removes related documents, file storage entries, vector data, and BM25 cache entries when possible.')
    TEMP.add_heading('3.6.3 Document Upload and Processing', level=3)
    paragraph('The system shall allow users to upload supported document formats. The maximum file size is 100 MB. The system shall support PDF, DOCX, TXT, and MD files, including multi-file upload. After upload, the system stores the file, creates a document record, and processes the document asynchronously.')
    paragraph('Acceptance criteria: supported files are accepted; unsupported file types are rejected; document status changes from pending to processing and then completed or failed; extracted chunks and metadata are stored for retrieval.')
    TEMP.add_heading('3.6.4 Retrieval and Reranking', level=3)
    paragraph('The system shall retrieve relevant chunks using the selected retrieval mode or comparison modes. Supported retrieval modes include vector, keyword, hybrid, and agentic. Hybrid retrieval shall combine BM25 and vector search using RRF. Optional CrossEncoder reranking shall reorder candidate chunks before answer generation.')
    paragraph('Acceptance criteria: vector, keyword, and hybrid retrieval return ranked chunks; retrieval parameters such as top_k, vector threshold, keyword threshold, and vector weight can be configured; rerank scores are attached when reranking is enabled.')
    TEMP.add_heading('3.6.5 Question Answering and Evidence Formatting', level=3)
    paragraph('The system shall build LLM prompts using the retrieved evidence, conversation history, dynamic answer format hints, and language policy. The LLM shall be instructed to use only provided evidence, cite sources, and state insufficient evidence when the documents do not support an answer.')
    paragraph('Acceptance criteria: the generated answer matches the language of the user question; key claims include source tags when evidence is available; insufficient evidence is handled conservatively.')
    TEMP.add_heading('3.6.6 Answer Evaluation and Recommendation', level=3)
    paragraph('The system shall evaluate generated answers using retrieval confidence and answer quality metrics. These metrics include groundedness, correctness, completeness, clarity, answerability, claim coverage, unsupported claim rate, semantic groundedness, and final score. The system selects or recommends the better-supported answer based on predefined scoring signals.')
    paragraph('Acceptance criteria: answer evaluation returns a final score and quality breakdown; sources are used to judge claim support; low-evidence answers are not presented as certainly correct.')
    TEMP.add_heading('3.6.7 Result Display and Evidence Review', level=3)
    paragraph('The system shall display answers in a clear format and include source evidence when available. Users should be able to review document names, source chunks, retrieval metadata, and evaluation scores so that the answer can be verified.')
    paragraph('Acceptance criteria: answer output includes selected answer text; source labels are available; retrieved evidence or chunk references can be inspected; evaluation scores are displayed or stored for analysis.')
    TEMP.add_heading('3.6.8 Offline Evaluation and Training Support', level=3)
    paragraph('The system shall provide scripts and logs for retrieval evaluation, embedding triplet training, reranker training, judge dataset generation, judge evaluation, and reportable metric summaries. These outputs support systematic improvement and final report evidence.')
    paragraph('Acceptance criteria: evaluation logs include retrieval metrics; embedding training history includes validation/test accuracy; reranker history includes F1, MRR@10, and NDCG@10; judge/evaluator tests verify support-scoring helpers.')
    TEMP.add_heading('3.6.9 Logging and Error Handling', level=3)
    paragraph('The system shall log important activities and errors, including upload failures, parsing errors, retrieval failures, LLM failures, answer evaluation results, and document processing status. User-facing error messages should be understandable and should not expose sensitive internal details.')
    paragraph('Acceptance criteria: failed document processing records an error message; invalid inputs produce clear errors; the system continues operating after recoverable failures.')

    TEMP.add_heading('3.7 Non-Functional Requirements', level=2)
    caption('Table 3.2: Non-Functional Requirements')
    table(['Requirement ID', 'Non-Functional Requirement', 'Description'], [
        ['NFR1', 'Performance', 'The system should return normal knowledge-base answers within an acceptable interactive response time; existing end-to-end sample logs show approximately 4-5 seconds average latency for tested settings.'],
        ['NFR2', 'Usability', 'The system should provide simple interfaces for login, knowledge base management, document upload, chat, evidence review, and settings.'],
        ['NFR3', 'Reliability', 'The system should handle invalid input and failed processing without crashing, using document statuses such as pending, processing, completed, and failed.'],
        ['NFR4', 'Security and Privacy', 'The system should use password hashing, session-based access, and ownership checks to protect user documents and conversations.'],
        ['NFR5', 'Scalability', 'The architecture should support growth through configurable storage, Chroma/Milvus vector database options, and modular retrieval components.'],
        ['NFR6', 'Maintainability', 'The codebase should be organized into Flask blueprints, services, models, utilities, scripts, tests, and documentation.'],
        ['NFR7', 'Transparency and Explainability', 'The system should expose sources, retrieval metadata, rerank scores, and answer evaluation scores when available.'],
        ['NFR8', 'Compatibility', 'The system should support common document formats, modern browsers, local deployment, and optional Docker-based services.'],
    ], [0.75, 1.55, 4.0])

    TEMP.add_heading('3.8 Detailed Non-Functional Requirements', level=2)
    TEMP.add_heading('3.8.1 Performance', level=3)
    paragraph('The system should provide answers within an acceptable time for interactive use. Existing end-to-end evaluation logs show average latency of approximately 4-5 seconds for sampled hybrid retrieval and generation settings. Longer preprocessing time is acceptable for large documents if status feedback is available.')
    TEMP.add_heading('3.8.2 Usability', level=3)
    paragraph('Users should be able to upload documents, ask questions, view answers, inspect evidence, and adjust settings without needing to understand internal retrieval algorithms. Error messages should be clear and actionable.')
    TEMP.add_heading('3.8.3 Reliability', level=3)
    paragraph('The system should not crash when users upload unsupported files, submit empty questions, ask questions with weak evidence, or encounter LLM/retrieval errors. Failed document processing should be recorded using the failed status and an error message.')
    TEMP.add_heading('3.8.4 Security and Data Privacy', level=3)
    paragraph('The system handles user-uploaded documents and conversation records, so access control is important. Passwords should be hashed, user ownership should be checked, and session-based access should prevent normal users from viewing another user\'s data.')
    TEMP.add_heading('3.8.5 Scalability', level=3)
    paragraph('The system should support future expansion in users, documents, and retrieval backends. Chroma supports local persistence, Milvus supports a scalable vector database option, and MinIO can be used for object storage style deployment.')
    TEMP.add_heading('3.8.6 Maintainability', level=3)
    paragraph('The codebase should remain modular. Flask blueprints handle routes, services handle business logic, models define database tables, utilities handle factories and helpers, scripts handle evaluation/training workflows, and tests validate important behaviours.')
    TEMP.add_heading('3.8.7 Transparency and Explainability', level=3)
    paragraph('The system should not only output an answer, but also provide source evidence and evaluation signals where available. This helps users judge whether the answer is sufficiently supported by the uploaded documents.')

    TEMP.add_heading('3.9 Use Case Analysis', level=2)
    paragraph('The main actor is the authenticated user. The user manages knowledge bases, uploads documents, asks questions, reviews answers and evidence, and configures retrieval/model settings. The system actor performs parsing, chunking, indexing, retrieval, reranking, generation, evaluation, and logging.')
    caption('Table 3.3: Use Case Summary')
    table(['Use Case ID', 'Use Case Name', 'Actor', 'Description'], [
        ['UC1', 'Register/Login', 'User', 'The user creates an account, logs in, logs out, or requests password reset.'],
        ['UC2', 'Create Knowledge Base', 'User', 'The user creates or manages a knowledge base for documents.'],
        ['UC3', 'Upload and Process Document', 'User/System', 'The user uploads documents and the system processes them into retrievable chunks.'],
        ['UC4', 'Ask Knowledge Base Question', 'User/System', 'The user asks a question and the system retrieves evidence and generates an answer.'],
        ['UC5', 'View Answer, Sources, and Scores', 'User', 'The user reviews answer text, source chunks, metadata, and evaluation scores.'],
        ['UC6', 'Configure Retrieval/Model Settings', 'User/Admin', 'The user or administrator updates model provider, retrieval mode, thresholds, weights, and top_k settings.'],
    ], [0.8, 1.4, 1.1, 3.0])

    TEMP.add_heading('3.10 Detailed Use Case Descriptions', level=2)
    use_cases = [
        ('Table 3.4: Use Case Description for Register/Login', [['Use Case ID', 'UC1'], ['Use Case Name', 'Register/Login'], ['Actor', 'User'], ['Precondition', 'The user has access to the web application.'], ['Main Flow', 'The user registers or logs in; the system validates credentials and creates a session.'], ['Alternative Flow', 'Invalid credentials or reset requests are handled with clear messages.'], ['Postcondition', 'The user is authenticated or receives a reset workflow response.']]),
        ('Table 3.5: Use Case Description for Create Knowledge Base', [['Use Case ID', 'UC2'], ['Use Case Name', 'Create Knowledge Base'], ['Actor', 'User'], ['Precondition', 'The user is logged in.'], ['Main Flow', 'The user enters knowledge base information; the system validates uniqueness and stores the record.'], ['Alternative Flow', 'Duplicate names or invalid cover images are rejected.'], ['Postcondition', 'A user-owned knowledge base is available.']]),
        ('Table 3.6: Use Case Description for Upload and Process Document', [['Use Case ID', 'UC3'], ['Use Case Name', 'Upload and Process Document'], ['Actor', 'User/System'], ['Precondition', 'A knowledge base exists.'], ['Main Flow', 'The user uploads supported files; the system stores files, creates document records, parses text, chunks content, embeds chunks, and indexes them.'], ['Alternative Flow', 'Unsupported files or parsing failures are recorded and shown as errors.'], ['Postcondition', 'Documents are completed or failed with status information.']]),
        ('Table 3.7: Use Case Description for Ask Knowledge Base Question', [['Use Case ID', 'UC4'], ['Use Case Name', 'Ask Knowledge Base Question'], ['Actor', 'User/System'], ['Precondition', 'The knowledge base contains processed chunks.'], ['Main Flow', 'The user asks a question; the system retrieves chunks using selected retrieval mode, reranks if enabled, builds evidence context, and generates an answer.'], ['Alternative Flow', 'If evidence is insufficient, the system returns a conservative insufficient-evidence answer.'], ['Postcondition', 'An answer and source metadata are produced.']]),
        ('Table 3.8: Use Case Description for View Answer, Sources, and Scores', [['Use Case ID', 'UC5'], ['Use Case Name', 'View Answer, Sources, and Scores'], ['Actor', 'User'], ['Precondition', 'A question has been answered.'], ['Main Flow', 'The user views answer text, evidence sources, chunk IDs, retrieval metadata, and answer evaluation scores.'], ['Alternative Flow', 'If no evidence exists, the system indicates that sources are unavailable.'], ['Postcondition', 'The user can verify the generated answer.']]),
        ('Table 3.9: Use Case Description for Configure Retrieval/Model Settings', [['Use Case ID', 'UC6'], ['Use Case Name', 'Configure Retrieval/Model Settings'], ['Actor', 'User/Admin'], ['Precondition', 'The user has access to settings.'], ['Main Flow', 'The user updates LLM, embedding, retrieval mode, thresholds, vector weight, top_k, or agentic settings.'], ['Alternative Flow', 'Invalid settings are rejected or constrained to safe ranges.'], ['Postcondition', 'Future retrieval and generation use the updated settings.']]),
    ]
    for title, rows in use_cases:
        caption(title)
        table(['Item', 'Description'], rows, [1.4, 4.8])

    TEMP.add_heading('3.11 Requirement Traceability Matrix', level=2)
    paragraph('The requirement traceability matrix links requirements to use cases and verification evidence. This ensures that important system functions can be checked during testing and evaluation.')
    caption('Table 3.10: Requirement Traceability Matrix')
    table(['Requirement ID', 'Related Use Case', 'Verification Method / Evidence'], [
        ['FR1', 'UC1', 'Authentication routes, password reset service, and user model checks.'],
        ['FR2', 'UC2', 'KnowledgebaseService and knowledge base API/route testing.'],
        ['FR3', 'UC3', 'tests/test_document_upload_multi.py verifies multi-file upload behaviour.'],
        ['FR4-FR5', 'UC3', 'DocumentService, TextSplitter, vector store entries, and chunk metadata inspection.'],
        ['FR7-FR11', 'UC4', 'RetrievalService and logs/retrieval_eval_v2_hybrid_k10_t015.json.'],
        ['FR12-FR14', 'UC4/UC5', 'RAGService, AnswerEvaluatorService, tests/test_answer_evaluator_service.py.'],
        ['FR15', 'UC6', 'SettingsService and settings API routes.'],
        ['FR16', 'UC4/UC5', 'docs/embedding_training_history.md, docs/reranker_training_history.md, tests/test_judge_evaluator_service.py.'],
    ], [1.0, 1.4, 3.8])

    TEMP.add_heading('3.12 Project Planning Summary', level=2)
    paragraph('The project was planned and developed through requirement analysis, system design, module implementation, integration, testing, evaluation, and report preparation. The detailed Work Breakdown Structure and Gantt chart are provided in the appendix. This section summarizes the main development phases.')
    caption('Table 3.11: Project Planning Summary')
    table(['Phase', 'Main Activities', 'Output'], [
        ['Phase 1: Requirement Analysis', 'Identify users, scope, functional requirements, non-functional requirements, risks, and constraints.', 'Requirement specification'],
        ['Phase 2: System Design', 'Design system architecture, database models, document workflow, retrieval modes, evaluation framework, and user interface.', 'Design diagrams and module plan'],
        ['Phase 3: Implementation', 'Implement authentication, knowledge bases, document processing, retrieval, RAG, answer evaluation, settings, and sessions.', 'Working system prototype'],
        ['Phase 4: Integration', 'Connect frontend, backend services, storage, vector database, LLM provider, reranker, and evaluation outputs.', 'Integrated system'],
        ['Phase 5: Testing and Evaluation', 'Run unit tests, retrieval experiments, embedding training, reranker training, and answer evaluation analysis.', 'Test results and evaluation tables'],
        ['Phase 6: Report Preparation', 'Prepare report chapters, screenshots, diagrams, references, appendices, and final evidence summaries.', 'Final report'],
    ], [1.3, 3.3, 1.5])
    paragraph('The detailed Gantt chart is provided in the appendix together with supporting diagrams, screenshots, test cases, and evaluation results.')

    TEMP.add_heading('3.13 Summary', level=2)
    paragraph('This chapter presented the requirements for the Intelligent Document Q&A and Knowledge Base System. The revised requirements reflect the actual final system, including user authentication, knowledge base management, multi-file document upload, parent-child chunking, vector and keyword retrieval, hybrid RRF, reranking, LLM answer generation, answer evaluation, settings management, and offline evaluation/training support.')
    paragraph('These requirements provide the basis for the system design and implementation described in Chapter 4 and the testing and evaluation discussed in Chapter 5.')
    page_break()

    return TEMP


def replace_chapters():
    if not SOURCE.exists():
        raise FileNotFoundError(SOURCE)
    doc = Document(SOURCE)
    chapter1 = find_paragraph(doc, 'Chapter 1: Introduction')
    chapter4 = find_paragraph(doc, 'Chapter 4: System Design and Implementation')
    body = doc._body._element
    start_idx = list(body).index(chapter1._p)
    end_idx = list(body).index(chapter4._p)

    for child in list(body)[start_idx:end_idx]:
        body.remove(child)

    revised = build_revised_chapters()
    insert_before = chapter4._p
    for child in list(revised._body._element):
        if child.tag.endswith('}sectPr'):
            continue
        body.insert(body.index(insert_before), deepcopy(child))

    doc.save(OUTPUT)
    print(OUTPUT)


if __name__ == '__main__':
    replace_chapters()
