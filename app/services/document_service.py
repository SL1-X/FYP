from app.models.document import Document as DocumentModel
from app.services.base_service import BaseService
import os
import io
import time
from app.services.storage_service import storage_service
from app.services.parser_service import parser_service
from app.services.vector_service import vector_service
from app.config import Config
from app.models.knowledgebase import Knowledgebase
import uuid
from app.utils.text_splitter import TextSplitter
from concurrent.futures import ThreadPoolExecutor
from langchain_core.documents import Document
from flask import current_app, has_app_context
from app.utils.vlm_client import vlm_client, is_informative_image


class DocumentService(BaseService[DocumentModel]):
    IMAGE_CAPTION_PROMPT = (
        "Describe this image concisely for RAG retrieval. "
        "Focus on visible entities, labels, relationships, and key facts. "
        "Output the response strictly in English. "
        "If the image is just a company logo, a decorative element, a solid background, "
        "or a meaningless UI element without educational or informational value, "
        "output exactly SKIP_IMAGE and nothing else."
    )

    def __init__(self):
        super().__init__()
        self.executor = ThreadPoolExecutor(max_workers=4)
        self.backfill_executor = ThreadPoolExecutor(max_workers=2)

    @staticmethod
    def _normalize_page_num(value):
        try:
            page = int(value)
            return page if page > 0 else None
        except Exception:
            return None

    def _build_page_to_meta(self, chunks):
        page_to_meta = {}
        for chunk in chunks or []:
            metadata = dict(getattr(chunk, "metadata", {}) or {})
            page = self._normalize_page_num(metadata.get("page"))
            if page is None:
                continue
            page_to_meta.setdefault(page, metadata)
        return page_to_meta

    @staticmethod
    def _build_fallback_meta(chunks, *, doc_id, doc_name, source, file_type):
        for chunk in chunks or []:
            metadata = dict(getattr(chunk, "metadata", {}) or {})
            if metadata:
                metadata.setdefault("source", str(source or ""))
                metadata.setdefault("h1", "")
                metadata.setdefault("h2", "")
                metadata.setdefault("h3", "")
                metadata.setdefault("file_type", str(file_type or ""))
                return metadata
        return {
            "source": str(source or ""),
            "h1": "",
            "h2": "",
            "h3": "",
            "file_type": str(file_type or ""),
            "doc_id": str(doc_id or ""),
            "doc_name": str(doc_name or ""),
        }

    @staticmethod
    def _prepend_section_path(content: str, metadata: dict) -> str:
        text = str(content or "").strip()
        section_title = str((metadata or {}).get("section_title") or "").strip()
        if not text or not section_title:
            return text
        prefix = f"[所属章节：{section_title}]"
        if text.startswith(prefix):
            return text
        return f"{prefix}\n\n{text}"

    @staticmethod
    def _is_timeout_exception(exc: Exception) -> bool:
        timeout_types: list[type[BaseException]] = [TimeoutError]
        try:
            from openai import APITimeoutError

            timeout_types.append(APITimeoutError)
        except Exception:
            pass
        try:
            from requests.exceptions import Timeout as RequestsTimeout

            timeout_types.append(RequestsTimeout)
        except Exception:
            pass
        return isinstance(exc, tuple(timeout_types))

    def _call_vlm_with_single_retry(self, pil_img, *, page_num):
        try:
            return vlm_client.describe_image(
                pil_img,
                prompt=self.IMAGE_CAPTION_PROMPT,
                max_retries=0,
                request_timeout_seconds=60,
            )
        except Exception as first_exc:
            if not self._is_timeout_exception(first_exc):
                raise
            self.logger.warning(
                "VLM timeout on page %s. Model might be cold-starting. Sleeping 5s before retry...",
                page_num,
            )
            time.sleep(5)
            try:
                return vlm_client.describe_image(
                    pil_img,
                    prompt=self.IMAGE_CAPTION_PROMPT,
                    max_retries=0,
                    request_timeout_seconds=60,
                )
            except Exception as second_exc:
                if self._is_timeout_exception(second_exc):
                    self.logger.warning(
                        "VLM timeout for image on page %s, skipping.",
                        page_num,
                    )
                raise

    def upload(self, kb_id, file_data, filename):
        file_uploaded = False
        file_path = None
        try:
            with self.session() as session:
                kb = (
                    session.query(Knowledgebase)
                    .filter(Knowledgebase.id == kb_id)
                    .first()
                )
                if not kb:
                    raise ValueError(f"Knowledge base{kb_id}")
            # 
            file_ext = os.path.splitext(filename)[1]
            if file_ext:
                file_ext = file_ext[1:].lower()
            else:
                raise ValueError(f":{filename}")
            # ID,
            doc_id = uuid.uuid4().hex[:32]
            # ,Actions
            file_path = f"documents/{kb_id}/{doc_id}/{filename}"
            try:
                storage_service.upload_file(file_path, file_data)
                file_uploaded = True
            except Exception as storage_error:
                self.logger.error(f"UploadError:{storage_error}")
                raise ValueError(f"Upload failed: {str(storage_error)}")
            with self.transaction() as session:
                doc = DocumentModel(
                    id=doc_id,
                    kb_id=kb_id,
                    name=filename,
                    file_path=file_path,
                    file_type=file_ext,
                    file_size=len(file_data),
                    status="pending",  # Document StatusProcessing
                )
                session.add(doc)
                session.flush()
                session.refresh(doc)
                doc_dict = doc.to_dict()
                self.logger.info(f"Upload:{doc_id}")
            return doc_dict
        except Exception as e:
            if file_uploaded and file_path:
                try:
                    storage_service.delete_file(file_path)
                except Exception as delete_error:
                    self.logger.warning(f"DeleteUpload:{delete_error}")
            raise

    def list_by_kb(self, kb_id, page, page_size, status=None):
        with self.session() as session:
            query = session.query(DocumentModel).filter(DocumentModel.kb_id == kb_id)
            if status:
                query.filter(DocumentModel.status == status)
            return self.paginate_query(
                query,  # 
                page=page,  # Current
                page_size=page_size,  # 
                order_by=DocumentModel.created_at.desc(),  # Sort Field
            )

    def process(self, doc_id):
        app_obj = current_app._get_current_object() if has_app_context() else None
        with self.session() as session:
            doc = (
                session.query(DocumentModel).filter(DocumentModel.id == doc_id).first()
            )
            if not doc:
                raise ValueError(f"{doc_id}")
            if doc.status == "processing":
                self.logger.info(f"{doc_id}Processing,")
                return
        self.logger.info(f":{doc_id}")
        # 
        future = self.executor.submit(self._process_document, doc_id, app_obj)

        def exception_callback(future):
            try:
                # ,
                future.result()
            except Exception as e:
                self.logger.error(f":{doc_id},Error:{e}", exc_info=True)

        future.add_done_callback(exception_callback)

    def _run_async_image_backfill(
        self,
        app,
        *,
        collection_name,
        doc_id,
        doc_name,
        source,
        images,
        page_to_meta,
        fallback_meta,
    ):
        if not images:
            self.logger.info(
                "Image backfill skipped for doc_id=%s: no images extracted",
                doc_id,
            )
            return
        if app is None:
            self.logger.warning("Image backfill skipped for doc_id=%s: missing Flask app context", doc_id)
            return

        try:
            from PIL import Image
        except Exception as e:
            self.logger.warning("Image backfill skipped for doc_id=%s: PIL unavailable err=%s", doc_id, e)
            return

        with app.app_context():
            total_images = len(images)
            success_count = 0
            failed_count = 0
            prepared_count = 0
            image_docs = []
            image_ids = []
            self.logger.info(
                "Image backfill started doc_id=%s source=%s images=%s",
                doc_id,
                source,
                total_images,
            )
            self.logger.info(
                "Image backfill anchor-mode doc_id=%s mode=page_to_meta_no_vector_lookup",
                doc_id,
            )
            try:
                for image in images:
                    image_page = getattr(image, "page_num", None)
                    image_idx = getattr(image, "image_index", None)
                    try:
                        pil_img = Image.open(io.BytesIO(image.image_bytes))
                        pil_img.load()
                    except Exception as e:
                        failed_count += 1
                        self.logger.warning(
                            "Image backfill decode-failed doc_id=%s page=%s image_index=%s err=%s",
                            doc_id,
                            image_page,
                            image_idx,
                            e,
                        )
                        continue

                    if not is_informative_image(pil_img):
                        failed_count += 1
                        self.logger.debug(
                            "Image backfill filtered-out doc_id=%s page=%s image_index=%s size=%s",
                            doc_id,
                            image_page,
                            image_idx,
                            getattr(pil_img, "size", None),
                        )
                        continue

                    try:
                        caption = self._call_vlm_with_single_retry(
                            pil_img,
                            page_num=image_page,
                        )
                    except Exception as e:
                        failed_count += 1
                        if not self._is_timeout_exception(e):
                            self.logger.warning(
                                "Image backfill VLM failure doc_id=%s page=%s image_index=%s err=%s",
                                doc_id,
                                image_page,
                                image_idx,
                                e,
                            )
                        continue

                    caption_text = str(caption or "").strip()
                    if not caption_text:
                        failed_count += 1
                        self.logger.warning(
                            "Image backfill empty-caption doc_id=%s page=%s image_index=%s",
                            doc_id,
                            image_page,
                            image_idx,
                        )
                        continue
                    if caption_text.upper() == "SKIP_IMAGE":
                        failed_count += 1
                        self.logger.info(
                            "Image backfill vlm-skip doc_id=%s page=%s image_index=%s",
                            doc_id,
                            image_page,
                            image_idx,
                        )
                        continue

                    page_num = self._normalize_page_num(getattr(image, "page_num", None))
                    anchor_meta = dict(page_to_meta.get(page_num, fallback_meta) or {})
                    content_page = page_num if page_num is not None else "Unknown"
                    chunk_id = f"{doc_id}_img_{content_page}_{getattr(image, 'image_index', 0)}_{uuid.uuid4().hex[:8]}"
                    metadata = {
                        **anchor_meta,
                        "id": chunk_id,
                        "chunk_id": chunk_id,
                        "doc_id": doc_id,
                        "doc_name": doc_name,
                        "source": str(source or anchor_meta.get("source") or ""),
                        "chunk_type": "image_caption",
                        "chunk_level": "image",
                        "image_index": int(getattr(image, "image_index", 0) or 0),
                        "image_ext": str(getattr(image, "image_ext", "") or ""),
                    }
                    if page_num is not None:
                        metadata["page"] = page_num
                    image_docs.append(
                        Document(
                            page_content=f"[Image on Page {content_page}]: {caption_text}",
                            metadata=metadata,
                        )
                    )
                    image_ids.append(chunk_id)
                    prepared_count += 1

                if image_docs:
                    vector_service.add_documents(
                        collection_name=collection_name,
                        documents=image_docs,
                        ids=image_ids,
                    )
                    success_count = len(image_docs)
                    self.logger.info(
                        "Image backfill added %s chunks for doc_id=%s",
                        len(image_docs),
                        doc_id,
                    )
            except Exception as e:
                failed_count += max(prepared_count - success_count, 0)
                failed_count += max(total_images - (prepared_count + failed_count), 0)
                app.logger.error("Image backfill crashed: %s", e, exc_info=True)
            finally:
                app.logger.info(
                    "Image backfill FINISHED for %s. Success: %s, Failed/Skipped: %s",
                    doc_name,
                    success_count,
                    failed_count,
                )
                self.logger.info(
                    "Image backfill summary doc_id=%s total=%s prepared=%s inserted=%s failed_or_skipped=%s",
                    doc_id,
                    total_images,
                    prepared_count,
                    success_count,
                    failed_count,
                )

    def _process_document(self, doc_id, app=None):
        try:
            self.logger.info(f":{doc_id}")
            with self.transaction() as session:
                doc = (
                    session.query(DocumentModel)
                    .filter(DocumentModel.id == doc_id)
                    .first()
                )
                if not doc:
                    self.logger.error(f":{doc_id}")
                    return
                # ,
                need_cleanup = doc.status in ["completed", "failed"]
                # , ,Chunk Size,
                if need_cleanup:
                    doc.chunk_count = 0
                    doc.error_message = ""
                # Processing
                doc.status = "processing"
                # ,
                session.flush()
                # 
                kb_id = doc.kb_id
                file_path = doc.file_path
                file_type = doc.file_type
                doc_name = doc.name
                # Knowledge basechromadb
                collection_name = f"kb_{doc.kb_id}"
                kb = (
                    session.query(Knowledgebase)
                    .filter(Knowledgebase.id == kb_id)
                    .first()
                )
                if not kb:
                    raise ValueError(f"Knowledge base does not exist")
                kb_chunk_size = int(kb.chunk_size or 0)
                kb_chunk_overlap = int(kb.chunk_overlap or 0)
            # 
            if need_cleanup:
                try:
                    # ,DeleteID
                    vector_service.delete_documents(
                        collection_name=collection_name, filter={"doc_id": doc_id}
                    )
                except Exception as e:
                    self.logger.warning(f"DeleteFailed:{e}")

            self.logger.info(f"{doc_id}processing")
            # Content
            file_data = storage_service.download_file(file_path)
            # ,Content
            parse_result = parser_service.parse_with_assets(
                file_data,
                file_type,
                original_filename=doc_name,
            )
            langchain_docs = parse_result.chunks
            pdf_images = parse_result.pdf_images
            self.logger.info(f"{len(langchain_docs)}documents")
            if not langchain_docs:
                raise ValueError(f"Content")
            page_to_meta = self._build_page_to_meta(langchain_docs)
            fallback_meta = self._build_fallback_meta(
                langchain_docs,
                doc_id=doc_id,
                doc_name=doc_name,
                source=doc_name,
                file_type=file_type,
            )
            # ,Knowledge base
            use_auto_chunking = kb_chunk_size <= 0
            splitter = TextSplitter(
                chunk_size=kb_chunk_size if not use_auto_chunking else None,
                chunk_overlap=kb_chunk_overlap if not use_auto_chunking else None,
                auto_tune=use_auto_chunking,
            )
            # 
            chunks = splitter.split_documents(
                langchain_docs, doc_id=doc_id, file_type=file_type
            )
            if not chunks:
                raise ValueError(f"{doc_id}")
            self.logger.info(f"{len(chunks)}")
            # langchain document
            documents = []
            for chunk in chunks:
                raw_meta = dict(chunk.get("metadata") or {})
                page_content = str(chunk.get("text") or "")
                if bool(getattr(Config, "RAG_PREPEND_SECTION_PATH", True)):
                    page_content = self._prepend_section_path(page_content, raw_meta)
                # langchain document
                doc_obj = Document(
                    page_content=page_content,
                    metadata={
                        "doc_id": doc_id,  # ID
                        "doc_name": doc_name,  # Document Name
                        "chunk_index": chunk["chunk_index"],  # 
                        "id": chunk["id"],  # ID
                        "chunk_id": chunk["id"],  # ID
                        **raw_meta,
                    },
                )
                documents.append(doc_obj)
            # ID, chunk["id"]=ID_index
            chunk_ids = [chunk["id"] for chunk in chunks]
            # ,
            vector_service.add_documents(
                collection_name=collection_name, documents=documents, ids=chunk_ids
            )
            if str(file_type or "").lower() == "pdf" and pdf_images:
                backfill_future = self.backfill_executor.submit(
                    self._run_async_image_backfill,
                    app,
                    collection_name=collection_name,
                    doc_id=doc_id,
                    doc_name=doc_name,
                    source=doc_name,
                    images=pdf_images,
                    page_to_meta=page_to_meta,
                    fallback_meta=fallback_meta,
                )

                def backfill_exception_callback(fut):
                    try:
                        fut.result()
                    except Exception as e:
                        self.logger.error(
                            "Image backfill failed for doc_id=%s err=%s",
                            doc_id,
                            e,
                            exc_info=True,
                        )

                backfill_future.add_done_callback(backfill_exception_callback)

            with self.transaction() as session:
                doc = (
                    session.query(DocumentModel)
                    .filter(DocumentModel.id == doc_id)
                    .first()
                )
                if doc:
                    doc.status = "completed"
                    doc.chunk_count = len(chunks)
            self.logger.info(f"{doc_id},Chunk Count{len(chunks)}")

        except Exception as e:
            # ,Failed,
            with self.transaction() as session:
                doc = (
                    session.query(DocumentModel)
                    .filter(DocumentModel.id == doc_id)
                    .first()
                )
                if doc:
                    doc.status = "failed"
                    doc.error_message = str(e)[:500]
                    session.flush()
                    session.refresh(doc)
            self.logger.error(f"{doc_id}Error:{e}")

    def get_status(self, doc_id):
        with self.session() as session:
            doc = (
                session.query(DocumentModel).filter(DocumentModel.id == doc_id).first()
            )
            if not doc:
                raise ValueError(f"{doc_id}")
            return {
                "id": doc.id,
                "kb_id": doc.kb_id,
                "name": doc.name,
                "status": doc.status,
                "chunk_count": doc.chunk_count or 0,
                "error_message": doc.error_message or "",
                "updated_at": doc.updated_at.isoformat() if doc.updated_at else None,
            }

    def delete(self, doc_id):
        """
        Delete,Delete,Upload,Delete
        """
        with self.session() as session:
            doc = (
                session.query(DocumentModel).filter(DocumentModel.id == doc_id).first()
            )
            if not doc:
                raise ValueError(f"{doc_id}")
            kb_id = doc.kb_id
            file_path = doc.file_path
            collection_name = f"kb_{kb_id}"
        try:
            # 1.Delete
            vector_service.delete_documents(
                collection_name=collection_name, filter={"doc_id": doc_id}
            )
            self.logger.info(f"Delete{doc_id}")
        except Exception as e:
            self.logger.warning(f"DeleteFailed:{str(e)}")

        # 2.Delete
        storage_service.delete_file(file_path)
        self.logger.info(f"Delete{doc_id}:{file_path}")
        # 3.Delete
        with self.transaction() as session:
            doc = (
                session.query(DocumentModel).filter(DocumentModel.id == doc_id).first()
            )
            if doc:
                session.delete(doc)
                session.flush()
                self.logger.info(f"Delete{doc_id}")


document_service = DocumentService()
