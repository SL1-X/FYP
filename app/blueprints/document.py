"""
文档相关的路由
"""

from flask import Blueprint, request, flash, render_template, redirect, url_for
import os
from app.blueprints.utils import success_response, error_response, handle_api_error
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


@bp.route("/api/v1/knowledgebases/<kb_id>/documents", methods=["POST"])
@handle_api_error
def api_upload(kb_id):
    files = request.files.getlist("files")
    if not files:
        files = request.files.getlist("file")
    if not files:
        return error_response("没有文件字段", 400)

    valid_files = [uploaded_file for uploaded_file in files if uploaded_file.filename]
    if not valid_files:
        return error_response("没有选中任何文件", 400)

    custom_name = request.form.get("name", "").strip()
    if custom_name and len(valid_files) > 1:
        return error_response("批量上传时不支持自定义单一文档名称，请留空或逐个上传", 400)

    prepared_files = []
    for uploaded_file in valid_files:
        if not allowed_file(uploaded_file.filename):
            return error_response(
                f"文件类型不允许上传，只允许:{', '.join(Config.ALLOWED_EXTENSIONS)}",
                400,
            )
        file_data = uploaded_file.read()
        if len(file_data) > Config.MAX_FILE_SIZE:
            return error_response(
                f"文件大小超过了最大的大小:{Config.MAX_FILE_SIZE} bytes", 400
            )
        filename = uploaded_file.filename
        if custom_name:
            # 获取原始文件扩展名，例如 .pdf
            original_ext = os.path.splitext(uploaded_file.filename)[1]
            if not os.path.splitext(custom_name)[1] and original_ext:
                filename = custom_name + original_ext
            else:
                filename = custom_name
        if not filename or not filename.strip():
            return error_response("文件名必须存在", 400)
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
                logger.error(f"自动处理任务提交失败:{doc_dict['id']},错误:{e}")
            doc_dict["auto_process_started"] = auto_process_started
            if auto_process_error:
                doc_dict["auto_process_error"] = auto_process_error
            uploaded_items.append(doc_dict)
        except Exception as e:
            failed_items.append({"filename": filename, "error": str(e)})

    if not uploaded_items:
        first_error = failed_items[0]["error"] if failed_items else "上传失败"
        return error_response(first_error, 400)

    is_single_upload = len(prepared_files) == 1 and not failed_items
    if is_single_upload:
        doc_dict = uploaded_items[0]
        if doc_dict.get("auto_process_started") is False:
            return success_response(doc_dict, "上传成功，但自动处理启动失败，请稍后重试")
        return success_response(doc_dict, "上传成功，已自动开始处理")

    response_data = {
        "items": uploaded_items,
        "success_count": len(uploaded_items),
        "failed_count": len(failed_items),
        "errors": failed_items,
        "total_count": len(prepared_files),
    }
    if failed_items:
        return success_response(response_data, "部分文档上传成功，请查看失败详情")
    return success_response(
        response_data, f"上传成功，已自动开始处理{len(uploaded_items)}个文档"
    )


@bp.route("/api/v1/documents/<doc_id>/process", methods=["POST"])
@handle_api_error
def api_process(doc_id):
    try:
        document_service.process(doc_id)
        return success_response({"message": "文档处理任务已经提交"})
    except ValueError as e:
        return error_response(str(e), 400)
    except Exception as e:
        return error_response(f"处理文档失败:{str(e)}", 500)


@bp.route("/api/v1/documents/<doc_id>/status", methods=["GET"])
@handle_api_error
def api_doc_status(doc_id):
    doc_status = document_service.get_status(doc_id)
    return success_response(doc_status)


@bp.route("/documents/<doc_id>/chunks")
@login_required
def document_chunks(doc_id):
    doc = document_service.get_by_id(DocumentModel, doc_id)
    if not doc:
        flash("文档不存在", "error")
        return redirect(url_for("knowledgebase.kb_list"))
    kb = kb_service.get_by_id(doc.kb_id)
    if not kb:
        flash("知识库不存在", "error")
        return redirect(url_for("knowledgebase.kb_list"))
    # 获取分块列表
    try:
        # 组合向量数据库的集合名称
        collection_name = f"kb_{doc.kb_id}"
        # 构建过滤条件，按文档ID进行过滤
        filter_dict = {"doc_id": doc_id}
        results = vector_service.similarity_search_with_score(
            collection_name=collection_name, query="", k=10000, filter=filter_dict
        )
        logger.debug("vector_service returned %s chunks for doc_id=%s", len(results), doc_id)
        # 这个doc指的chromdb里的Document对象
        document_vectors = [doc for doc, _ in results]
        # 按chunk_index 进行排序，保证顺序和原始文档顺序是一样的
        document_vectors.sort(key=lambda d: d.metadata.get("chunk_index", 0))
        chunks_data = []
        for document_vector in document_vectors:
            chunks_data.append(
                {
                    "id": document_vector.metadata.get("id"),  # 文本分块ID
                    "content": document_vector.page_content,  # 分块的文本内容
                    "chunk_index": document_vector.metadata.get(
                        "chunk_index"
                    ),  # 分块在文档中的索引
                    "metadata": document_vector.metadata,
                }
            )
    except Exception as e:
        logger.error(f"获取分块数据失败:{e}")
        chunks_data = []
    return render_template(
        "document_chunks.html", kb=kb, document=doc.to_dict(), chunks=chunks_data
    )


@bp.route("/api/v1/documents/<doc_id>", methods=["DELETE"])
@handle_api_error
def api_delete(doc_id):
    try:
        document_service.delete(doc_id)
        return success_response({"message": "文档删除成功"})
    except ValueError as e:
        return error_response(str(e), 400)
    except Exception as e:
        return error_response(f"删除文档失败:{str(e)}", 500)
