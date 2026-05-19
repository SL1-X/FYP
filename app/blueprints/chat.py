"""
Chat
"""

from flask import (
    Blueprint,
    request,
    flash,
    render_template,
    redirect,
    url_for,
    Response,
    stream_with_context,
)
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from app.blueprints.utils import (
    success_response,
    error_response,
    handle_api_error,
    get_current_user_or_error,
    get_pagination_params,
    check_ownership,
)
from app.utils.logger import get_logger
from app.utils.auth import login_required, api_login_required, get_current_user
import json
from app.services.chat_service import chat_service
from app.services.knowledgebase_service import kb_service
from app.services.chat_session_service import session_service
from app.services.answer_evaluator_service import answer_evaluator_service
from app.services.settings_service import settings_service

logger = get_logger(__name__)

bp = Blueprint("chat", __name__)


@bp.route("/chat")
@login_required
def chat_view():
    current_user = get_current_user()
    result = kb_service.list(user_id=current_user["id"], page=1, page_size=100)
    return render_template("chat.html", knowledgebases=result["items"])


@bp.route("/api/v1/chat", methods=["POST"])
@handle_api_error
@api_login_required
def common_chat():
    # Chat,Knowledge base
    current_user, err = get_current_user_or_error()
    if err:
        return err
    #  JSON 
    data = request.get_json()
    question = data["question"].strip()
    if not question:
        return error_response(f"User question is empty", 400)
    session_id = data.get("session_id")
    # 
    temperature = float(data.get("temperature", 0.7))
    temperature = max(0.0, min(temperature, 2.0))
    
    # 
    history = None
    if session_id:
        # CurrentUser
        history_messages = session_service.get_messages(session_id, current_user["id"])
        # , 20 
        history = [
            {"role": message.get("role"), "content": message.get("content")}
            for message in history_messages[-20:]  #  20 
        ]
    else:
        chat_session = session_service.create_session(user_id=current_user["id"])
        session_id = chat_session["id"]
    # UserSaveCurrent
    session_service.add_message(session_id, "user", question)

    @stream_with_context
    def generate():
        try:
            # Content
            full_answer = ""
            for chunk in chat_service.chat_stream(question=question, history=history, temperature=temperature):
                if chunk.get("type") == "content":
                    full_answer += chunk.get("content")
                yield f"data: {json.dumps(chunk,ensure_ascii=False)}\n\n"
            yield "data: [DONE]\n\n"
            if full_answer:
                session_service.add_message(session_id, "assistant", full_answer)
        except Exception as e:
            logger.error(f"Streaming output error: {e}")
            error_chunk = {"type": "error", "content": str(e)}
            yield f"data: {json.dumps(error_chunk,ensure_ascii=False)}\n\n"

    response = Response(
        generate(),
        mimetype="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
            "Content-Type": "text/event-stream; charset=utf-8",
        },
    )
    return response


@bp.route("/api/v1/sessions", methods=["POST"])
@api_login_required
@handle_api_error
def api_create_session():
    # Chat,Knowledge base
    current_user, err = get_current_user_or_error()
    if err:
        return err
    # JSON
    data = request.get_json()
    # 
    title = data.get("title", "")
    kb_id = data.get("kb_id")

    session_dict = session_service.create_session(
        user_id=current_user["id"], title=title, kb_id=kb_id
    )
    return success_response(session_dict)


@bp.route("/api/v1/sessions", methods=["GET"])
@api_login_required
@handle_api_error
def api_list_sessions():
    # Chat,Knowledge base
    current_user, err = get_current_user_or_error()
    if err:
        return err
    page, page_size = get_pagination_params(max_page_size=1000)
    result = session_service.list_sessions(
        current_user["id"], page=page, page_size=page_size
    )
    return success_response(result)


@bp.route("/api/v1/sessions/<session_id>", methods=["DELETE"])
@api_login_required
@handle_api_error
def api_delete_session(session_id):
    current_user, err = get_current_user_or_error()
    if err:
        return err
    success = session_service.delete_session(session_id, current_user["id"])
    if success:
        return success_response(None, "Session deleted successfully")
    else:
        return error_response("Failed to delete session", 404)


@bp.route("/api/v1/sessions", methods=["DELETE"])
@api_login_required
@handle_api_error
def api_delete_all_session():
    current_user, err = get_current_user_or_error()
    if err:
        return err
    success = session_service.delete_all_session(current_user["id"])
    if success:
        return success_response(None, "All sessions deleted successfully")
    else:
        return error_response("Failed to delete all sessions", 404)


@bp.route("/api/v1/sessions/<session_id>", methods=["GET"])
@api_login_required
@handle_api_error
def api_get_session(session_id):
    current_user, err = get_current_user_or_error()
    if err:
        return err
    session_obj = session_service.get_session_by_id(session_id, current_user["id"])
    if not session_obj:
        return error_response("Session does not exist", 404)
    messages = session_service.get_messages(session_id, current_user["id"])
    return success_response({"session": session_obj, "messages": messages})


@bp.route("/api/v1/knowledgebases/<kb_id>/chat", methods=["POST"])
@handle_api_error
@api_login_required
def rag_chat(kb_id):
    # Knowledge baseChat
    current_user, err = get_current_user_or_error()
    if err:
        return err
    kb = kb_service.get_by_id(kb_id)
    # Knowledge baseUserKnowledge base
    has_permission, err = check_ownership(kb["user_id"], current_user["id"], "Knowledge base")
    if not has_permission:
        return err
    data = request.get_json()
    question = data.get("question", "").strip()
    session_id = data.get("session_id")
    max_tokens = int(data.get("max_tokens", 1024))
    max_tokens = max(1, min(max_tokens, 10240))
    settings = settings_service.get()
    
    # Retrieval Settings
    temperature = float(data.get("temperature") or 0.7)
    temperature = max(0.0, min(temperature, 2.0))
    default_retrieval_mode = settings.get("retrieval_mode", "hybrid")
    retrieval_mode = data.get("retrieval_mode") or default_retrieval_mode
    raw_chat_style = str(data.get("chat_style") or "balanced").strip().lower()
    chat_style = (
        raw_chat_style
        if raw_chat_style in {"balanced", "accurate", "creative", "compare"}
        else "balanced"
    )
    default_top_k = settings.get("top_k", 15)
    top_k = int(default_top_k if data.get("top_k") in (None, "") else data.get("top_k"))
    top_k = max(1, min(top_k, 20))
    default_vector_threshold = settings.get("vector_threshold", 0.05)
    vector_threshold = float(
        default_vector_threshold
        if data.get("vector_threshold") in (None, "")
        else data.get("vector_threshold")
    )
    vector_threshold = max(0.0, min(vector_threshold, 1.0))
    default_vector_weight = settings.get("vector_weight", 0.3)
    vector_weight = float(
        default_vector_weight
        if data.get("vector_weight") in (None, "")
        else data.get("vector_weight")
    )
    vector_weight = max(0.0, min(vector_weight, 1.0))
    default_keyword_threshold = settings.get("keyword_threshold", 0.5)
    keyword_threshold = float(
        default_keyword_threshold
        if data.get("keyword_threshold") in (None, "")
        else data.get("keyword_threshold")
    )
    keyword_threshold = max(0.0, min(keyword_threshold, 1.0))

    # ()
    history = None
    if session_id:
        history_messages = session_service.get_messages(session_id, current_user["id"])
        history = [
            {"role": message.get("role"), "content": message.get("content")}
            for message in history_messages[-20:]
        ]
    
    # 
    if not session_id:
        chat_session = session_service.create_session(
            user_id=current_user["id"], kb_id=kb_id
        )
        session_id = chat_session["id"]
    # SaveUser
    session_service.add_message(session_id, "user", question)

    logger.debug("rag_chat keyword_threshold=%s", keyword_threshold)
    @stream_with_context
    def generate():
        try:
            logger.debug("rag_chat stream start keyword_threshold=%s", keyword_threshold)
            #  all : vector / keyword / hybrid 
            if retrieval_mode == "all":
                mode_order = ["vector", "keyword", "hybrid"]
                mode_labels = {
                    "vector": "Vector Retrieval",
                    "keyword": "BM25",
                    "hybrid": "Hybrid Retrieval",
                }
                multi_answers = {}
                sources_map = {}
                metadata_map = {}

                def run_one_mode(mode):
                    mode_answer = ""
                    mode_sources = []
                    mode_metadata = {}
                    for chunk in chat_service.ask_stream(
                        kb_id,
                        question=question,
                        history=history,
                        temperature=temperature,
                        retrieval_mode=mode,
                        top_k=top_k,
                        vector_threshold=vector_threshold,
                        vector_weight=vector_weight,
                        keyword_threshold=keyword_threshold,
                        chat_style=chat_style,
                    ):
                        chunk_type = chunk.get("type")
                        if chunk_type == "content":
                            mode_answer += chunk.get("content", "")
                        elif chunk_type == "done":
                            mode_sources = chunk.get("sources", [])
                            mode_metadata = chunk.get("metadata", {})
                    return mode, mode_answer, mode_sources, mode_metadata

                for mode in mode_order:
                    yield f"data: {json.dumps({'type': 'mode_start', 'mode': mode, 'label': mode_labels.get(mode, mode)}, ensure_ascii=False)}\n\n"

                with ThreadPoolExecutor(max_workers=3) as executor:
                    future_map = {
                        executor.submit(run_one_mode, mode): mode for mode in mode_order
                    }
                    for future in as_completed(future_map):
                        mode, mode_answer, mode_sources, mode_metadata = future.result()
                        multi_answers[mode] = mode_answer
                        sources_map[mode] = mode_sources
                        metadata_map[mode] = mode_metadata
                        yield f"data: {json.dumps({'type': 'mode_done', 'mode': mode, 'content': mode_answer, 'sources': mode_sources, 'metadata': mode_metadata}, ensure_ascii=False)}\n\n"

                evaluation_summary = answer_evaluator_service.evaluate_multi_mode_answers(
                    question=question,
                    multi_answers=multi_answers,
                    sources_map=sources_map,
                )
                best_mode = evaluation_summary.get("best_mode")

                final_chunk = {
                    "type": "done",
                    "content": "",
                    "multi_answers": multi_answers,
                    "sources_map": sources_map,
                    "metadata_map": metadata_map,
                    "evaluation_summary": evaluation_summary,
                    "best_mode": best_mode,
                }
                yield f"data: {json.dumps(final_chunk,ensure_ascii=False)}\n\n"
                yield "data: [DONE]\n\n"
                # Save, 3  assistant 
                if any(multi_answers.values()):
                    best_label = mode_labels.get(best_mode, best_mode) if best_mode else "Unknown"
                    combined_answer = "\n\n".join(
                        [f"## Recommended Mode: {best_label}"]
                        + [
                            f"### {mode_labels.get(mode, mode)}\n\n{multi_answers.get(mode, '')}"
                            for mode in mode_order
                        ]
                    )
                    combined_sources = []
                    for mode in mode_order:
                        mode_sources = sources_map.get(mode, [])
                        for src in mode_sources:
                            src_copy = dict(src)
                            src_copy["mode"] = mode
                            combined_sources.append(src_copy)
                    session_service.add_message(
                        session_id, "assistant", combined_answer, combined_sources
                    )
                return

            # 
            full_answer = ""
            sources = None
            for chunk in chat_service.ask_stream(
                kb_id,
                question=question,
                history=history,
                temperature=temperature,
                retrieval_mode=retrieval_mode,
                top_k=top_k,
                vector_threshold=vector_threshold,
                vector_weight=vector_weight,
                keyword_threshold=keyword_threshold,
                chat_style=chat_style,
            ):
                if chunk.get("type") == "content":
                    full_answer += chunk.get("content", "")
                elif chunk.get("type") == "done":
                    sources = chunk.get("sources")
                yield f"data: {json.dumps(chunk,ensure_ascii=False)}\n\n"
            yield "data: [DONE]\n\n"
            if full_answer:
                session_service.add_message(
                    session_id, "assistant", full_answer, sources
                )

        except Exception as e:
            logger.error(f"Streaming output error: {e}")
            error_chunk = {"type": "error", "content": str(e)}
            yield f"data: {json.dumps(error_chunk,ensure_ascii=False)}\n\n"

    response = Response(
        generate(),
        mimetype="text/event-stream",  ## Content
        headers={  # 
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
            "Content-Type": "text/event-stream; charset=utf-8",
        },
    )
    return response
