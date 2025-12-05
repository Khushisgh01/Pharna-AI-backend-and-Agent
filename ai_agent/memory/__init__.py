# ai_agent/memory/__init__.py
"""
Memory management for the AI Agent system.
Provides buffered conversation history with a sliding window.
"""

from typing import List, Dict, Any
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage

class ConversationMemory:
    """
    Manages conversation history with a buffer window.
    Stores the last N messages to keep context manageable.
    """
    
    def __init__(self, max_messages: int = 10):
        """
        Initialize conversation memory.
        
        Args:
            max_messages: Maximum number of message pairs (user+ai) to keep in memory.
                         For example, max_messages=10 means 20 total messages (10 pairs).
        """
        self.max_messages = max_messages
        self.history: List[Dict[str, Any]] = []
    
    def add_user_message(self, message: str):
        """Add a user message to the conversation history."""
        self.history.append({
            "role": "user",
            "content": message
        })
        self._trim_history()
    
    def add_ai_message(self, message: str):
        """Add an AI message to the conversation history."""
        self.history.append({
            "role": "assistant",
            "content": message
        })
        self._trim_history()
    
    def _trim_history(self):
        """
        Keep only the most recent messages within the buffer window.
        Maintains max_messages * 2 total messages (user+ai pairs).
        """
        max_total = self.max_messages * 2
        if len(self.history) > max_total:
            # Keep the most recent messages
            self.history = self.history[-max_total:]
    
    def get_langchain_messages(self) -> List:
        """
        Convert stored history to LangChain message format for the agent.
        
        Returns:
            List of LangChain HumanMessage and AIMessage objects.
        """
        messages = []
        for msg in self.history:
            if msg["role"] == "user":
                messages.append(HumanMessage(content=msg["content"]))
            elif msg["role"] == "assistant":
                messages.append(AIMessage(content=msg["content"]))
        return messages
    
    def get_context_string(self) -> str:
        """
        Get conversation history as a formatted string.
        Useful for injecting into system prompts.
        
        Returns:
            Formatted conversation history string.
        """
        if not self.history:
            return "No previous conversation."
        
        context_parts = []
        for msg in self.history:
            role = "User" if msg["role"] == "user" else "Assistant"
            context_parts.append(f"{role}: {msg['content']}")
        
        return "\n".join(context_parts)
    
    def clear(self):
        """Clear all conversation history."""
        self.history = []
    
    def get_last_n_messages(self, n: int) -> List[Dict[str, Any]]:
        """
        Get the last N messages from history.
        
        Args:
            n: Number of messages to retrieve.
        
        Returns:
            List of the most recent N messages.
        """
        return self.history[-n:] if len(self.history) >= n else self.history
    
    def to_dict(self) -> Dict[str, Any]:
        """Export memory state for serialization."""
        return {
            "max_messages": self.max_messages,
            "history": self.history
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'ConversationMemory':
        """Restore memory state from serialization."""
        memory = cls(max_messages=data["max_messages"])
        memory.history = data["history"]
        return memory


# Session-based memory manager (for multi-user support)
class SessionMemoryManager:
    """
    Manages multiple conversation memories for different sessions/users.
    Each session gets its own isolated conversation history.
    """
    
    def __init__(self, max_messages_per_session: int = 10):
        """
        Initialize session memory manager.
        
        Args:
            max_messages_per_session: Buffer size for each session.
        """
        self.max_messages = max_messages_per_session
        self.sessions: Dict[str, ConversationMemory] = {}
    
    def get_session(self, session_id: str) -> ConversationMemory:
        """
        Get or create a conversation memory for a specific session.
        
        Args:
            session_id: Unique identifier for the session/user.
        
        Returns:
            ConversationMemory instance for this session.
        """
        if session_id not in self.sessions:
            self.sessions[session_id] = ConversationMemory(max_messages=self.max_messages)
        return self.sessions[session_id]
    
    def clear_session(self, session_id: str):
        """Clear history for a specific session."""
        if session_id in self.sessions:
            self.sessions[session_id].clear()
    
    def delete_session(self, session_id: str):
        """Remove a session entirely."""
        if session_id in self.sessions:
            del self.sessions[session_id]
    
    def get_all_sessions(self) -> List[str]:
        """Get list of all active session IDs."""
        return list(self.sessions.keys())


# Global session manager instance (singleton pattern)
_global_session_manager = None

def get_session_manager() -> SessionMemoryManager:
    """
    Get the global session memory manager (singleton).
    Creates it if it doesn't exist.
    
    Returns:
        The global SessionMemoryManager instance.
    """
    global _global_session_manager
    if _global_session_manager is None:
        _global_session_manager = SessionMemoryManager(max_messages_per_session=10)
    return _global_session_manager