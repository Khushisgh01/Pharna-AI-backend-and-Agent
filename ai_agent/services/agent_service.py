# ai_agent/services/agent_service.py
import json
import logging
from typing import Iterable
from ..memory import ConversationMemory

logger = logging.getLogger(__name__)

def _chunk_to_payload(chunk) -> str:
    """Normalize a yielded chunk into a string payload."""
    try:
        if hasattr(chunk, "content"):
            content = chunk.content
            return content if isinstance(content, str) else str(content)
        if isinstance(chunk, (dict, list)):
            return json.dumps(chunk, ensure_ascii=False)
        return str(chunk)
    except Exception as e:
        logger.exception("Error converting chunk to payload: %s", e)
        return f"[error serializing chunk: {e}]"

def stream_master_agent_response(query: str, session_memory: ConversationMemory) -> Iterable[bytes]:
    """
    Stream agent response with memory support.
    
    Args:
        query: User's query
        session_memory: ConversationMemory instance for this session
        
    Yields:
        SSE-formatted bytes
    """
    from ..agents import master_agent
    
    # Temporarily set the agent's memory to this session's memory
    original_memory = master_agent.memory
    master_agent.memory = session_memory
    
    try:
        stream_gen = master_agent.invoke(query)
    except Exception as e:
        err = {"error": f"Agent invocation failed: {e}"}
        yield f"data: {json.dumps(err, ensure_ascii=False)}\n\n".encode("utf-8")
        yield f"data: {json.dumps({'done': True})}\n\n".encode("utf-8")
        master_agent.memory = original_memory
        return

    try:
        for chunk in stream_gen:
            payload_str = _chunk_to_payload(chunk)
            sse = f"data: {json.dumps({'chunk': payload_str}, ensure_ascii=False)}\n\n"
            yield sse.encode("utf-8")
    except GeneratorExit:
        logger.info("Client disconnected during streaming.")
        master_agent.memory = original_memory
        return
    except Exception as e:
        logger.exception("Error while streaming agent response: %s", e)
        err = {"error": f"Streaming error: {str(e)}"}
        yield f"data: {json.dumps(err, ensure_ascii=False)}\n\n".encode("utf-8")
    finally:
        master_agent.memory = original_memory

    yield f"data: {json.dumps({'done': True})}\n\n".encode("utf-8")