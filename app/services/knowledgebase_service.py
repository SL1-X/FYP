from app.models.knowledgebase import Knowledgebase
from app.services.base_service import BaseService
from app.models.document import Document as DocumentModel
import os
from app.services.storage_service import storage_service
from app.config import Config
from app.services.vector_service import vector_service
from app.services.bm25_cache_service import bm25_cache_service


class KnowledgebaseService(BaseService[Knowledgebase]):
    AUTO_CHUNK_SENTINEL = 0
    MANUAL_CHUNK_MIN = 200
    MANUAL_CHUNK_MAX = 2200
    MANUAL_OVERLAP_MAX = 400

    def _normalize_chunk_params(self, chunk_mode, chunk_size, chunk_overlap):
        mode = str(chunk_mode or "auto").strip().lower()
        if mode in {"auto", "system"}:
            return self.AUTO_CHUNK_SENTINEL, self.AUTO_CHUNK_SENTINEL, "auto"
        if mode != "manual":
            raise ValueError("chunk_mode must be either 'auto' or 'manual'")

        try:
            size = int(chunk_size)
            overlap = int(chunk_overlap)
        except (TypeError, ValueError) as exc:
            raise ValueError("Chunk size and overlap must be integers") from exc

        if size < self.MANUAL_CHUNK_MIN or size > self.MANUAL_CHUNK_MAX:
            raise ValueError(
                f"Chunk size must be within {self.MANUAL_CHUNK_MIN}-{self.MANUAL_CHUNK_MAX}"
            )
        if overlap < 0 or overlap > min(self.MANUAL_OVERLAP_MAX, size // 2):
            raise ValueError(
                f"Chunk overlap must be within 0-{min(self.MANUAL_OVERLAP_MAX, size // 2)}"
            )
        return size, overlap, "manual"

    def create(
        self,
        name,
        user_id,
        description,
        chunk_mode,
        chunk_size,
        chunk_overlap,
        cover_image_data,
        cover_image_filename,
    ):
        if cover_image_data and cover_image_filename:
            # .
            file_ext_without_dot = (
                os.path.splitext(cover_image_filename)[1][1:].lower()
                if "." in cover_image_filename
                else ""
            )
            if not file_ext_without_dot:
                raise ValueError(f"Cover image filename has no extension: {cover_image_filename}")
            if file_ext_without_dot not in Config.ALLOWED_IMAGE_EXTENSIONS:
                raise ValueError(
                    f"Unsupported cover image extension: {file_ext_without_dot}. Allowed: {', '.join(Config.ALLOWED_IMAGE_EXTENSIONS)}"
                )
            if len(cover_image_data) == 0:
                raise ValueError("Cover image upload is empty")
            if len(cover_image_data) > Config.MAX_IMAGE_SIZE:
                raise ValueError(
                    f"Cover image exceeds max size: {Config.MAX_IMAGE_SIZE/1024/1024} MB"
                )

        normalized_chunk_size, normalized_chunk_overlap, _ = self._normalize_chunk_params(
            chunk_mode, chunk_size, chunk_overlap
        )

        with self.transaction() as session:
            # Knowledge baseName
            existing_kb = session.query(Knowledgebase).filter(
                Knowledgebase.name == name,
                Knowledgebase.user_id == user_id
            ).first()
            
            if existing_kb:
                raise ValueError(f"Knowledge base name '{name}' already exists. Please use another name.")
            
            kb = Knowledgebase(
                name=name,
                user_id=user_id,
                description=description,
                chunk_size=normalized_chunk_size,
                chunk_overlap=normalized_chunk_overlap,
            )
            # Knowledge basesession
            session.add(kb)
            # session,Knowledge baseID
            session.flush()
            if cover_image_data and cover_image_filename:
                #   Using  .png .jpg .gif 
                file_ext_with_dot = os.path.splitext(cover_image_filename)[1].lower()
                cover_image_path = f"covers/{kb.id}{file_ext_with_dot}"
                self.logger.info(
                    "Uploading cover image for knowledge base id=%s src=%s dst=%s",
                    kb.id,
                    cover_image_filename,
                    cover_image_path,
                )
                storage_service.upload_file(cover_image_path, cover_image_data)
                self.logger.info("Cover image uploaded to %s", cover_image_path)
                kb.cover_image = cover_image_path
                session.flush()
            # kb
            session.refresh(kb)
            # 
            kb_dict = kb.to_dict()
            self.logger.info("Knowledge base created with id=%s", kb.id)
            return kb_dict

    def list(
        self,
        user_id,
        page,
        page_size,
        search="",
        sort_by="updated_at",
        sort_order="desc",
    ):
        with self.session() as session:
            query = session.query(Knowledgebase)
            # user_id, UserKnowledge base
            if user_id:
                query = query.filter(Knowledgebase.user_id == user_id)
            if search:
                search_pattern = f"%{search}%"
                query = query.filter(
                    (Knowledgebase.name.like(search_pattern))
                    | (Knowledgebase.description.like(search_pattern))
                )
            sort_field = None
            if sort_by == "name":
                sort_field = Knowledgebase.name
            elif sort_by == "updated_at":
                sort_field = Knowledgebase.updated_at
            else:
                sort_field = Knowledgebase.created_at
            if sort_order == "asc":
                query = query.order_by(sort_field.asc())
            else:
                query = query.order_by(sort_field.desc())
            # 
            total = query.count()
            # 
            offset = (page - 1) * page_size
            kbs = query.offset(offset).limit(page_size).all()
            items = []
            for kb in kbs:
                items.append(kb.to_dict())
            return {
                "items": items,
                "total": total,
                "page": page,
                "page_size": page_size,
            }

    def delete(self, kb_id):
        with self.transaction() as session:
            kb = session.query(Knowledgebase).filter(Knowledgebase.id == kb_id).first()
            if not kb:
                raise ValueError(f"Knowledge base not found: {kb_id}")
            kb_name = kb.name
            cover_image_path = kb.cover_image if kb.cover_image else None
            # Knowledge base
            documents = (
                session.query(DocumentModel).filter(DocumentModel.kb_id == kb_id).all()
            )
            # ID
            doc_ids = [doc.id for doc in documents]
            # 
            doc_file_paths = [doc.file_path for doc in documents if doc.file_path]
            # Knowledge baseName
            collection_name = f"kb_{kb_id}"
            # 1.Delete
            if doc_ids:
                try:
                    for doc_id in doc_ids:
                        try:
                            vector_service.delete_documents(
                                collection_name=collection_name,
                                filter={"doc_id": doc_id},
                            )
                        except Exception as e:
                            self.logger.warning("Failed to delete vectors for doc_id=%s", doc_id)
                except Exception as e:
                    self.logger.warning("Failed while deleting vectors: %s", e)
            # 2.Delete
            for file_path in doc_file_paths:
                if file_path:
                    try:
                        storage_service.delete_file(file_path)
                        self.logger.info("Deleted file %s", file_path)
                    except Exception as e:
                        self.logger.warning("Failed to delete file %s", file_path)
            # 3.DeleteKnowledge base
            if cover_image_path:
                try:
                    storage_service.delete_file(cover_image_path)
                    self.logger.info("Deleted cover image %s", cover_image_path)
                except Exception as e:
                    self.logger.warning("Failed to delete cover image: %s", e)
            # 4.DeleteKnowledge base
            session.delete(kb)
            bm25_cache_service.invalidate(collection_name)
            self.logger.info("Deleted knowledge base id=%s name=%s", kb_id, kb_name)
            return True

    #   def get_by_id(self, kb_id):
    #       kb = super().get_by_id(Knowledgebase, kb_id)
    #       if kb:
    #           return kb.to_dict()
    #       return None
    def get_by_id(self, kb_id: str):
        with self.session() as db_session:
            try:
                return (
                    db_session.query(Knowledgebase)
                    .filter(Knowledgebase.id == kb_id)
                    .first()
                    .to_dict()
                )
            except Exception as e:
                self.logger.error("Failed to fetch knowledge base by id: %s", e)
                return None

    def update(
        self, kb_id, cover_image_data, cover_image_filename, delete_cover, **kwargs
    ):
        with self.transaction() as session:
            kb = session.query(Knowledgebase).filter(Knowledgebase.id == kb_id).first()
            if not kb:
                return None
            # 
            old_cover_path = kb.cover_image if kb.cover_image else None
            if delete_cover:
                if old_cover_path:
                    # ,Delete
                    storage_service.delete_file(old_cover_path)
                    self.logger.info(f"Delete:{old_cover_path}")
                    # cover_imageNone
                    setattr(kb, "cover_image", None)
            elif cover_image_data and cover_image_filename:
                file_ext_with_dot = os.path.splitext(cover_image_filename)[1]
                file_ext_with_dot = file_ext_with_dot.lower()
                # 
                new_cover_path = f"covers/{kb_id}{file_ext_with_dot}"
                if old_cover_path:
                    storage_service.delete_file(old_cover_path)
                storage_service.upload_file(new_cover_path, cover_image_data)
                setattr(kb, "cover_image", new_cover_path)

            chunk_mode = kwargs.pop("chunk_mode", None)
            chunk_size_raw = kwargs.pop("chunk_size", None)
            chunk_overlap_raw = kwargs.pop("chunk_overlap", None)
            should_update_chunking = any(
                value is not None
                for value in (chunk_mode, chunk_size_raw, chunk_overlap_raw)
            )
            if should_update_chunking:
                effective_mode = (
                    str(chunk_mode).strip().lower()
                    if chunk_mode is not None
                    else "manual"
                )
                if effective_mode in {"auto", "system"}:
                    normalized_size, normalized_overlap, _ = self._normalize_chunk_params(
                        "auto", 0, 0
                    )
                else:
                    if chunk_size_raw is None:
                        current_size = int(kb.chunk_size or 0)
                        chunk_size_raw = current_size if current_size > 0 else 512
                    if chunk_overlap_raw is None:
                        current_overlap = int(kb.chunk_overlap or 0)
                        chunk_overlap_raw = current_overlap if current_overlap >= 0 else 50
                    normalized_size, normalized_overlap, _ = self._normalize_chunk_params(
                        "manual", chunk_size_raw, chunk_overlap_raw
                    )
                kb.chunk_size = normalized_size
                kb.chunk_overlap = normalized_overlap

            for key, value in kwargs.items():
                if hasattr(kb, key) and value is not None:
                    setattr(kb, key, value)
            # flushUsing kb
            session.flush()
            # ,
            session.refresh(kb)
            kb_dict = kb.to_dict()
            self.logger.info("Updated knowledge base id=%s name=%s", kb_id, kb.name)
            return kb_dict


kb_service = KnowledgebaseService()
