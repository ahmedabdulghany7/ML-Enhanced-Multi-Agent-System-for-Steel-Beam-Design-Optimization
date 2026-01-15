from abc import ABC, abstractmethod
from typing import Dict, Any
import time
import logging

class BaseAgent(ABC):
    """Abstract base class for all agents in the system"""
    
    def __init__(self, name: str, config: Dict[str, Any] = None):
        self.name = name
        self.config = config or {}
        self.logger = logging.getLogger(name)
        self.execution_history = []
    
    @abstractmethod
    async def execute(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """Execute the agent's main functionality"""
        pass
    
    def log_execution(self, input_state: Dict[str, Any], 
                     output_state: Dict[str, Any], 
                     execution_time: float):
        """Log execution details"""
        
        execution_record = {
            "timestamp": time.time(),
            "agent": self.name,
            "execution_time": execution_time,
            "input_keys": list(input_state.keys()),
            "output_keys": list(output_state.keys()),
            "success": "error" not in output_state
        }
        
        self.execution_history.append(execution_record)
        
        self.logger.info(
            f"Agent {self.name} executed in {execution_time:.2f}s. "
            f"Success: {execution_record['success']}"
        )
    
    def get_execution_stats(self) -> Dict[str, Any]:
        """Get execution statistics for this agent"""
        
        if not self.execution_history:
            return {"total_executions": 0}
        
        execution_times = [record["execution_time"] for record in self.execution_history]
        successes = [record["success"] for record in self.execution_history]
        
        return {
            "total_executions": len(self.execution_history),
            "average_execution_time": sum(execution_times) / len(execution_times),
            "min_execution_time": min(execution_times),
            "max_execution_time": max(execution_times),
            "success_rate": sum(successes) / len(successes),
            "last_execution": self.execution_history[-1]["timestamp"]
        }