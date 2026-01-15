import pytest
import asyncio
from unittest.mock import Mock, patch

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from workflows.langgraph_workflow import CellularBeamAnalysisWorkflow, CellularBeamWorkflowState

class TestCellularBeamWorkflow:
    
    @pytest.fixture
    def workflow(self):
        config = {"test_mode": True}
        return CellularBeamAnalysisWorkflow(config)
    
    @pytest.fixture
    def sample_design_parameters(self):
        return {
            "L": 4000, "H": 700, "Do": 560, "WP": 56,
            "FW": 162, "led": 488, "TF": 15, "TW": 9
        }
    
    def test_workflow_state_initialization(self):
        """Test workflow state initializes correctly"""
        
        state = CellularBeamWorkflowState()
        
        assert "design_parameters" in state
        assert "workflow_mode" in state
        assert "agents_completed" in state
        assert "errors" in state
        assert state["workflow_mode"] == "analysis"
    
    @pytest.mark.asyncio
    async def test_workflow_initialization(self, workflow):
        """Test workflow initializes correctly"""
        
        assert workflow.prediction_agent is not None
        assert workflow.evaluation_agent is not None
        assert workflow.design_optimization_agent is not None
        assert workflow.optimization_agent is not None
        assert workflow.rl_agent is not None
        assert workflow.gemini_agent is not None
    
    def test_decision_functions(self, workflow):
        """Test workflow decision functions"""
        
        # Test prediction decision
        state = CellularBeamWorkflowState({"workflow_mode": "analysis"})
        decision = workflow._decide_next_after_prediction(state)
        assert decision == "gemini"
        
        # Test optimization path decision
        state = CellularBeamWorkflowState({"workflow_mode": "optimization"})
        decision = workflow._decide_optimization_path(state)
        assert decision in ["design_optimization", "gemini"]

# Run tests with: pytest tests/test_workflows.py -v