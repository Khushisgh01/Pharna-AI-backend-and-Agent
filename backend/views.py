# backend/views.py
import json
import logging
import uuid
from django.http import StreamingHttpResponse, JsonResponse, HttpResponseBadRequest, HttpResponse
from django.views.decorators.http import require_POST, require_GET
from django.views.decorators.csrf import csrf_exempt
from ai_agent.services.agent_service import stream_master_agent_response
from ai_agent.memory import get_session_manager

logger = logging.getLogger(__name__)

@csrf_exempt
@require_POST
def stream_agent_chat(request):
    """
    POST endpoint that accepts JSON: {"query": "your question here", "session_id": "optional"}
    Returns a StreamingHttpResponse using SSE-style 'data: {...}\n\n' messages.
    
    The session_id allows maintaining conversation memory across multiple requests.
    """
    try:
        payload = json.loads(request.body.decode('utf-8'))
    except Exception:
        return HttpResponseBadRequest(json.dumps({"error": "invalid json"}), content_type="application/json")

    query = payload.get("query")
    if not query:
        return HttpResponseBadRequest(json.dumps({"error": "query field is required"}), content_type="application/json")
    
    # Get or create session ID
    session_id = payload.get("session_id")
    if not session_id:
        session_id = str(uuid.uuid4())
    
    # Get the session-specific memory
    session_manager = get_session_manager()
    session_memory = session_manager.get_session(session_id)
    
    # Add session_id to the first chunk so frontend can store it
    def stream_with_session():
        # First, send the session ID
        yield f"data: {json.dumps({'session_id': session_id})}\n\n".encode("utf-8")
        
        # Then stream the actual response
        for chunk in stream_master_agent_response(query, session_memory):
            yield chunk
    
    response = StreamingHttpResponse(stream_with_session(), content_type="text/event-stream")
    response["Cache-Control"] = "no-cache"
    response["X-Accel-Buffering"] = "no"
    response["Access-Control-Allow-Origin"] = "*"
    response["Access-Control-Allow-Credentials"] = "true"
    return response


@csrf_exempt
@require_POST
def chat_agent(request):
    """Non-streaming endpoint with session support."""
    try:
        payload = json.loads(request.body.decode('utf-8'))
    except Exception:
        return HttpResponseBadRequest(json.dumps({"error": "invalid json"}), content_type="application/json")

    query = payload.get("query")
    if not query:
        return HttpResponseBadRequest(json.dumps({"error": "query field is required"}), content_type="application/json")
    
    session_id = payload.get("session_id", str(uuid.uuid4()))
    session_manager = get_session_manager()
    session_memory = session_manager.get_session(session_id)

    full = []
    try:
        for chunk in stream_master_agent_response(query, session_memory):
            try:
                s = chunk.decode("utf-8")
                for line in s.splitlines():
                    if line.startswith("data: "):
                        raw = line[len("data: "):]
                        obj = json.loads(raw)
                        if obj.get("chunk"):
                            full.append(obj["chunk"])
                        if obj.get("error"):
                            return JsonResponse({"error": obj["error"]}, status=500)
            except Exception:
                full.append(str(chunk))
    except Exception as e:
        logger.exception("Error collecting non-stream response: %s", e)
        return JsonResponse({"error": str(e)}, status=500)

    return JsonResponse({
        "response": "".join(full),
        "session_id": session_id
    })


@csrf_exempt
@require_POST
def clear_session(request):
    """Clear memory for a specific session."""
    try:
        payload = json.loads(request.body.decode('utf-8'))
    except Exception:
        return HttpResponseBadRequest(json.dumps({"error": "invalid json"}), content_type="application/json")
    
    session_id = payload.get("session_id")
    if not session_id:
        return HttpResponseBadRequest(json.dumps({"error": "session_id required"}), content_type="application/json")
    
    session_manager = get_session_manager()
    session_manager.clear_session(session_id)
    
    return JsonResponse({"status": "success", "message": f"Session {session_id} cleared"})


@require_GET
def health_check(request):
    """Health endpoint."""
    try:
        from ai_agent.agents import master_agent
        return JsonResponse({"status": "healthy", "agent": "Master Agent"})
    except Exception as e:
        logger.exception("Health check failed: %s", e)
        return JsonResponse({"status": "unhealthy", "error": str(e)}, status=500)

    
def demo(request):
    from django.shortcuts import render
    return render(request, 'backend/chatroom.html')