"""

"""

from flask import Blueprint, request, flash, render_template, redirect, url_for
import os
from app.blueprints.utils import (
    success_response,
    error_response,
    handle_api_error,
    get_current_user_or_error,
    check_ownership,
)
from app.utils.logger import get_logger
from app.utils.file import allowed_file
from app.services.document_service import document_service
from app.services.vector_service import vector_service
from app.services.knowledgebase_service import kb_service
from app.config import Config
from app.utils.auth import login_required
from app.models.document import Document as DocumentModel


logger = get_logger(__name__)

bp = Blueprint("document", __name__)


def _safe_int(value):
    try:
        return int(value)
    except Exception:
        return None


def _resolve_chunk_id(metadata):
    if not isinstance(metadata, dict):
        return ""
    return str(metadata.get("id") or metadata.get("chunk_id") or "").strip()


@bp.route("/api/v1/knowledgebases/<kb_id>/documents", methods=["POST"])
@handle_api_error
def api_upload(kb_id):
    files = request.files.getlist("files")
    if not files:
        files = request.files.getlist("file")
    if not files:
        return error_response("No file field provided", 400)

    valid_files = [uploaded_file for uploaded_file in files if uploaded_file.filename]
    if not valid_files:
        return error_response("No files selected", 400)

    custom_name = request.form.get("name", "").strip()
    if custom_name and len(valid_files) > 1:
        return error_response("Batch upload does not support a single custom document name. Leave it empty or upload files one by one.", 400)

    prepared_files = []
    for uploaded_file in valid_files:
        if not allowed_file(uploaded_file.filename):
            return error_response(
                f"File type is not allowed. Allowed types: {', '.join(Config.ALLOWED_EXTENSIONS)}",
                400,
            )
        file_data = uploaded_file.read()
        if len(file_data) > Config.MAX_FILE_SIZE:
            return error_response(
                f"File size exceeds the max allowed size: {Config.MAX_FILE_SIZE} bytes", 400
            )
        filename = uploaded_file.filename
        if custom_name:
            # , .pdf
            original_ext = os.path.splitext(uploaded_file.filename)[1]
            if not os.path.splitext(custom_name)[1] and original_ext:
                filename = custom_name + original_ext
            else:
                filename = custom_name
        if not filename or not filename.strip():
            return error_response("Filename must not be empty", 400)
        prepared_files.append((filename, file_data))

    uploaded_items = []
    failed_items = []
    for filename, file_data in prepared_files:
        try:
            doc_dict = document_service.upload(kb_id, file_data, filename)
            auto_process_started = True
            auto_process_error = ""
            try:
                document_service.process(doc_dict["id"])
            except Exception as e:
                auto_process_started = False
                auto_process_error = str(e)
                logger.error(f"Failed:{doc_dict['id']},Error:{e}")
            doc_dict["auto_process_started"] = auto_process_started
            if auto_process_error:
                doc_dict["auto_process_error"] = auto_process_error
            uploaded_items.append(doc_dict)
        except Exception as e:
            failed_items.append({"filename": filename, "error": str(e)})

    if not uploaded_items:
        first_error = failed_items[0]["error"] if failed_items else "Upload failed"
        return error_response(first_error, 400)

    is_single_upload = len(prepared_files) == 1 and not failed_items
    if is_single_upload:
        doc_dict = uploaded_items[0]
        if doc_dict.get("auto_process_started") is False:
            return success_response(
                doc_dict, "Upload succeeded, but auto-processing failed to start."
            )
        return success_response(doc_dict, "Upload succeeded.")

    response_data = {
        "items": uploaded_items,
        "success_count": len(uploaded_items),
        "failed_count": len(failed_items),
        "errors": failed_items,
        "total_count": len(prepared_files),
    }
    if failed_items:
        return success_response(response_data, "Upload completed with some failures.")
    return success_response(
        response_data, f"Uploaded {len(uploaded_items)} document(s)."
    )


@bp.route("/api/v1/documents/<doc_id>/process", methods=["POST"])
@handle_api_error
def api_process(doc_id):
    try:
        document_service.process(doc_id)
        return success_response({"message": "Document processing task submitted"})
    except ValueError as e:
        return error_response(str(e), 400)
    except Exception as e:
        return error_response(f"Failed to process document: {str(e)}", 500)


@bp.route("/api/v1/documents/<doc_id>/status", methods=["GET"])
@handle_api_error
def api_doc_status(doc_id):
    doc_status = document_service.get_status(doc_id)
    return success_response(doc_status)


@bp.route("/api/v1/documents/<doc_id>/chunks/<chunk_id>/locator", methods=["GET"])
@handle_api_error
def api_chunk_locator(doc_id, chunk_id):
    current_user, err = get_current_user_or_error()
    if err:
        return err
    doc = document_service.get_by_id(DocumentModel, doc_id)
    if not doc:
        return error_response("Document does not exist", 404)
    kb = kb_service.get_by_id(doc.kb_id)
    if not kb:
        return error_response("Knowledge base does not exist", 404)
    has_permission, ownership_err = check_ownership(
        kb["user_id"], current_user["id"], "knowledgebase"
    )
    if not has_permission:
        return ownership_err

    collection_name = f"kb_{doc.kb_id}"
    try:
        results = vector_service.similarity_search_with_score(
            collection_name=collection_name,
            query="",
            k=10000,
            filter={"doc_id": doc_id},
        )
    except Exception as e:
        logger.error("Locator query failed doc_id=%s chunk_id=%s err=%s", doc_id, chunk_id, e)
        return error_response("Failed to query chunk locator", 500)

    vectors = [item for item, _ in results]
    if not vectors:
        return error_response("Chunk not found", 404)

    vectors.sort(
        key=lambda item: (
            _safe_int((item.metadata or {}).get("chunk_index"))
            if _safe_int((item.metadata or {}).get("chunk_index")) is not None
            else 10**9
        )
    )

    target_index = None
    chunk_id_str = str(chunk_id or "").strip()
    for idx, vector_doc in enumerate(vectors):
        resolved_id = _resolve_chunk_id(vector_doc.metadata or {})
        if resolved_id and resolved_id == chunk_id_str:
            target_index = idx
            break
    if target_index is None:
        return error_response("Chunk not found", 404)

    target_doc = vectors[target_index]
    target_meta = dict(target_doc.metadata or {})
    prev_doc = vectors[target_index - 1] if target_index > 0 else None
    next_doc = vectors[target_index + 1] if (target_index + 1) < len(vectors) else None

    resolved_chunk_id = _resolve_chunk_id(target_meta) or chunk_id_str
    payload = {
        "document": {
            "doc_id": str(doc.id),
            "doc_name": str(doc.name),
            "file_type": str(doc.file_type or ""),
        },
        "location": {
            "page": _safe_int(target_meta.get("page")),
            "chunk_index": _safe_int(target_meta.get("chunk_index")),
            "chunk_level": str(target_meta.get("chunk_level", "unknown") or "unknown"),
            "h1": str(target_meta.get("h1", "") or ""),
            "h2": str(target_meta.get("h2", "") or ""),
            "h3": str(target_meta.get("h3", "") or ""),
            "section_title": str(target_meta.get("section_title", "") or ""),
            "parent_chunk_id": target_meta.get("parent_chunk_id"),
        },
        "chunk": {
            "chunk_id": resolved_chunk_id,
            "content": str(target_doc.page_content or ""),
        },
        "context": {
            "prev_content": str(prev_doc.page_content or "") if prev_doc else "",
            "next_content": str(next_doc.page_content or "") if next_doc else "",
        },
        "jump_url": f"/documents/{doc_id}/chunks?focus={resolved_chunk_id}",
    }
    return success_response(payload)


@bp.route("/documents/<doc_id>/chunks")
@login_required
def document_chunks(doc_id):
    doc = document_service.get_by_id(DocumentModel, doc_id)
    if not doc:
        flash("Document does not exist", "error")
        return redirect(url_for("knowledgebase.kb_list"))
    kb = kb_service.get_by_id(doc.kb_id)
    if not kb:
        flash("Knowledge base does not exist", "error")
        return redirect(url_for("knowledgebase.kb_list"))
    # Chunk List
    try:
        # Name
        collection_name = f"kb_{doc.kb_id}"
        # ,ID
        filter_dict = {"doc_id": doc_id}
        results = vector_service.similarity_search_with_score(
            collection_name=collection_name, query="", k=10000, filter=filter_dict
        )
        logger.debug("vector_service returned %s chunks for doc_id=%s", len(results), doc_id)
        # docchromdbDocument
        document_vectors = [doc for doc, _ in results]
        # chunk_index ,
        document_vectors.sort(key=lambda d: d.metadata.get("chunk_index", 0))
        chunks_data = []
        for document_vector in document_vectors:
            chunks_data.append(
                {
                    "id": document_vector.metadata.get("id"),  # ID
                    "content": document_vector.page_content,  # Content
                    "chunk_index": document_vector.metadata.get(
                        "chunk_index"
                    ),  # 
                    "metadata": document_vector.metadata,
                }
            )
    except Exception as e:
        logger.error(f"ChunksFailed:{e}")
        chunks_data = []
    focus_chunk_id = str(request.args.get("focus") or "").strip()
    return render_template(
        "document_chunks.html",
        kb=kb,
        document=doc.to_dict(),
        chunks=chunks_data,
        focus_chunk_id=focus_chunk_id,
    )


@bp.route("/api/v1/documents/<doc_id>", methods=["DELETE"])
@handle_api_error
def api_delete(doc_id):
    try:
        document_service.delete(doc_id)
        return success_response({"message": "Document deleted successfully."})
    except ValueError as e:
        return error_response(str(e), 400)
    except Exception as e:
        return error_response(f"DeleteFailed:{str(e)}", 500)
