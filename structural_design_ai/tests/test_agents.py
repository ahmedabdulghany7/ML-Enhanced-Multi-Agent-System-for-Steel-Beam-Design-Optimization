import pytest
import asyncio
import pandas as pd
import numpy as np
from unittest.mock import Mock, patch

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agents.prediction_agent import EnhancedPredictionAgent
from agents.memory_manager import MemoryManager

class TestEnhancedPredictionAgent:
    
    @pytest.fixture
    def prediction_agent(self):
        config = {"model": {"random_state": 42}}
        return EnhancedPredictionAgent(config)
    
    @pytest.fixture
    def sample_design_parameters(self):
        return {
            "L": 4000, "H": 700, "Do": 560, "WP": 56,
            "FW": 162, "TF": 15, "TW": 9, "led": 488,
            "Fy": 235, "Fu": 360
        }
    
    @pytest.fixture
    def sample_training_data(self):
        # Create synthetic training data
        np.random.seed(42)
        n_samples = 100
        
        data = {
            "L": np.random.uniform(3000, 8000, n_samples),
            "H": np.random.uniform(400, 1000, n_samples),
            "Do": np.random.uniform(200, 600, n_samples),
            "WP": np.random.uniform(40, 200, n_samples),
            "FW": np.random.uniform(100, 200, n_samples),
            "TF": np.random.uniform(10, 25, n_samples),
            "TW": np.random.uniform(6, 15, n_samples),
            "led": np.random.uniform(300, 800, n_samples)
        }
        
        # Generate synthetic load values
        elastic_loads = []
        for i in range(n_samples):
            # Simplified load calculation
            load = (data["H"][i] * data["TF"][i] * data["FW"][i]) / 1000
            load *= (1 - 0.3 * data["Do"][i] / data["H"][i])  # Opening effect
            elastic_loads.append(load + np.random.normal(0, load * 0.1))
        
        data["Elastic Load"] = elastic_loads
        
        return pd.DataFrame(data)
    
    @pytest.mark.asyncio
    async def test_agent_initialization(self, prediction_agent):
        """Test agent initializes correctly"""
        assert prediction_agent.name == "EnhancedPredictionAgent"
        assert not prediction_agent.is_trained["elastic"]
        assert not prediction_agent.is_trained["inelastic"]
        assert not prediction_agent.is_trained["buckling"]
    
    @pytest.mark.asyncio
    async def test_error_handling(self, prediction_agent):
        """Test error handling for invalid inputs"""
        
        # Test with empty state
        result = await prediction_agent.execute({})
        
        assert "prediction_results" in result
        assert "error" in result["prediction_results"]
        assert result["agent_status"] == "failed"

class TestMemoryManager:
    
    @pytest.fixture
    def memory_manager(self):
        return MemoryManager(memory_size=100, persistence_path="test_memory")
    
    def test_episodic_memory_storage(self, memory_manager):
        """Test episodic memory storage and retrieval"""
        
        experience = {
            "analysis_type": "beam_analysis",
            "parameters": {"L": 4000, "H": 700},
            "result": {"load": 250.5}
        }
        
        memory_manager.store_episodic("TestAgent", experience, importance=0.8)
        
        # Retrieve memories
        memories = memory_manager.recall_episodic(limit=1)
        assert len(memories) == 1
        
        memory = memories[0]
        assert memory.agent == "TestAgent"
        assert memory.content == experience
        assert memory.importance_score == 0.8
    
    def test_semantic_memory_operations(self, memory_manager):
        """Test semantic memory storage and retrieval"""
        
        knowledge = {
            "optimal_height": 700,
            "efficiency_factor": 0.85,
            "design_principle": "minimize_weight_maximize_strength"
        }
        
        memory_manager.store_semantic("design_pattern_1", "OptimizationAgent", knowledge)
        
        # Retrieve semantic memory
        retrieved = memory_manager.recall_semantic("design_pattern_1")
        assert retrieved is not None
        assert retrieved.content == knowledge
        assert retrieved.access_count == 1
    
    def test_memory_search(self, memory_manager):
        """Test memory search functionality"""
        
        # Store multiple memories
        memory_manager.store_episodic("Agent1", {"topic": "beam optimization"})
        memory_manager.store_episodic("Agent2", {"topic": "load analysis"})
        memory_manager.store_semantic("key1", "Agent3", {"subject": "beam design optimization"})
        
        # Search for optimization-related memories
        results = memory_manager.search_memories("optimization")
        
        assert len(results) >= 2  # Should find both optimization-related memories
        
        # Verify search results contain relevant content
        optimization_found = any("optimization" in str(r.content).lower() for r in results)
        assert optimization_found
    
    def test_memory_summary(self, memory_manager):
        """Test memory summary generation"""
        
        # Add some memories
        memory_manager.store_episodic("Agent1", {"data": "episode1"})
        memory_manager.store_semantic("key1", "Agent2", {"data": "semantic1"})
        memory_manager.store_procedural("proc1", "Agent3", {"data": "procedure1"})
        
        summary = memory_manager.get_memory_summary()
        
        assert summary["episodic_count"] == 1
        assert summary["semantic_count"] == 1
        assert summary["procedural_count"] == 1
        assert summary["total_memories"] == 3

# Run tests with: pytest tests/test_agents.py -v