from typing import Dict, Any, List, Optional
import json
import os
from datetime import datetime
import logging
from dataclasses import dataclass, asdict
from collections import deque

@dataclass
class MemoryEntry:
    """Single memory entry"""
    timestamp: datetime
    agent: str
    entry_type: str  # 'episodic', 'semantic', 'procedural'
    content: Dict[str, Any]
    importance_score: float = 0.5
    access_count: int = 0
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            **asdict(self),
            'timestamp': self.timestamp.isoformat()
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'MemoryEntry':
        data['timestamp'] = datetime.fromisoformat(data['timestamp'])
        return cls(**data)

class MemoryManager:
    """Advanced memory management for AI agents"""
    
    def __init__(self, memory_size: int = 1000, persistence_path: str = "data/memory"):
        self.memory_size = memory_size
        self.persistence_path = persistence_path
        self.logger = logging.getLogger("MemoryManager")
        
        # Different memory types
        self.episodic_memory: deque = deque(maxlen=memory_size)  # Experiences
        self.semantic_memory: Dict[str, MemoryEntry] = {}        # Facts and knowledge
        self.procedural_memory: Dict[str, MemoryEntry] = {}      # Skills and procedures
        
        # Load existing memory
        self._load_memory()
    
    def store_episodic(self, agent: str, experience: Dict[str, Any], 
                      importance: float = 0.5) -> None:
        """Store episodic memory (experiences and events)"""
        entry = MemoryEntry(
            timestamp=datetime.now(),
            agent=agent,
            entry_type='episodic',
            content=experience,
            importance_score=importance
        )
        
        self.episodic_memory.append(entry)
        self.logger.debug(f"Stored episodic memory from {agent}")
    
    def store_semantic(self, key: str, agent: str, knowledge: Dict[str, Any],
                      importance: float = 0.7) -> None:
        """Store semantic memory (facts and knowledge)"""
        entry = MemoryEntry(
            timestamp=datetime.now(),
            agent=agent,
            entry_type='semantic',
            content=knowledge,
            importance_score=importance
        )
        
        self.semantic_memory[key] = entry
        self.logger.debug(f"Stored semantic memory: {key}")
    
    def store_procedural(self, procedure_name: str, agent: str, 
                        procedure: Dict[str, Any], importance: float = 0.8) -> None:
        """Store procedural memory (skills and procedures)"""
        entry = MemoryEntry(
            timestamp=datetime.now(),
            agent=agent,
            entry_type='procedural',
            content=procedure,
            importance_score=importance
        )
        
        self.procedural_memory[procedure_name] = entry
        self.logger.debug(f"Stored procedural memory: {procedure_name}")
    
    def recall_episodic(self, agent: Optional[str] = None, 
                       limit: int = 10) -> List[MemoryEntry]:
        """Recall recent episodic memories"""
        memories = list(self.episodic_memory)
        
        if agent:
            memories = [m for m in memories if m.agent == agent]
        
        # Sort by importance and recency
        memories.sort(key=lambda x: (x.importance_score, x.timestamp), reverse=True)
        
        # Update access count
        for memory in memories[:limit]:
            memory.access_count += 1
        
        return memories[:limit]
    
    def recall_semantic(self, key: str) -> Optional[MemoryEntry]:
        """Recall specific semantic memory"""
        if key in self.semantic_memory:
            entry = self.semantic_memory[key]
            entry.access_count += 1
            return entry
        return None
    
    def recall_procedural(self, procedure_name: str) -> Optional[MemoryEntry]:
        """Recall specific procedural memory"""
        if procedure_name in self.procedural_memory:
            entry = self.procedural_memory[procedure_name]
            entry.access_count += 1
            return entry
        return None
    
    def search_memories(self, query: str, memory_type: str = "all") -> List[MemoryEntry]:
        """Search memories by content"""
        results = []
        
        def search_in_content(content: Dict[str, Any], query: str) -> bool:
            query_lower = query.lower()
            content_str = str(content).lower()
            return query_lower in content_str
        
        if memory_type in ["all", "episodic"]:
            results.extend([
                m for m in self.episodic_memory 
                if search_in_content(m.content, query)
            ])
        
        if memory_type in ["all", "semantic"]:
            results.extend([
                m for m in self.semantic_memory.values()
                if search_in_content(m.content, query)
            ])
        
        if memory_type in ["all", "procedural"]:
            results.extend([
                m for m in self.procedural_memory.values()
                if search_in_content(m.content, query)
            ])
        
        # Sort by relevance (importance + access count)
        results.sort(key=lambda x: (x.importance_score * x.access_count), reverse=True)
        
        return results
    
    def get_memory_summary(self) -> Dict[str, Any]:
        """Get memory system summary"""
        return {
            "episodic_count": len(self.episodic_memory),
            "semantic_count": len(self.semantic_memory),
            "procedural_count": len(self.procedural_memory),
            "total_memories": len(self.episodic_memory) + len(self.semantic_memory) + len(self.procedural_memory),
            "most_accessed_semantic": max(self.semantic_memory.values(), 
                                        key=lambda x: x.access_count, default=None),
            "most_accessed_procedural": max(self.procedural_memory.values(),
                                          key=lambda x: x.access_count, default=None)
        }
    
    def _load_memory(self) -> None:
        """Load memory from persistence"""
        try:
            os.makedirs(self.persistence_path, exist_ok=True)
            
            # Load semantic memory
            semantic_path = os.path.join(self.persistence_path, "semantic.json")
            if os.path.exists(semantic_path):
                with open(semantic_path, 'r') as f:
                    data = json.load(f)
                    self.semantic_memory = {
                        k: MemoryEntry.from_dict(v) for k, v in data.items()
                    }
            
            # Load procedural memory
            procedural_path = os.path.join(self.persistence_path, "procedural.json")
            if os.path.exists(procedural_path):
                with open(procedural_path, 'r') as f:
                    data = json.load(f)
                    self.procedural_memory = {
                        k: MemoryEntry.from_dict(v) for k, v in data.items()
                    }
            
            self.logger.info("Memory loaded successfully")
            
        except Exception as e:
            self.logger.error(f"Failed to load memory: {str(e)}")
    
    def save_memory(self) -> None:
        """Save memory to persistence"""
        try:
            os.makedirs(self.persistence_path, exist_ok=True)
            
            # Save semantic memory
            semantic_path = os.path.join(self.persistence_path, "semantic.json")
            with open(semantic_path, 'w') as f:
                data = {k: v.to_dict() for k, v in self.semantic_memory.items()}
                json.dump(data, f, indent=2)
            
            # Save procedural memory
            procedural_path = os.path.join(self.persistence_path, "procedural.json")
            with open(procedural_path, 'w') as f:
                data = {k: v.to_dict() for k, v in self.procedural_memory.items()}
                json.dump(data, f, indent=2)
            
            self.logger.info("Memory saved successfully")
            
        except Exception as e:
            self.logger.error(f"Failed to save memory: {str(e)}")