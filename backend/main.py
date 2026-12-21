"""
FastAPI Backend for Autonomous Customer Churn Intelligence System
"""

import os
import json
import pandas as pd
from typing import Optional, List, Dict, Any
from fastapi import FastAPI, UploadFile, File, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from datetime import datetime
import uuid

# Import our modules
from ml_pipeline.pipeline import ChurnPipeline, ColumnMapper
from agents.orchestration import AgentOrchestrator
from rag.rag_engine import ChurnRAGSystem

# Initialize FastAPI
app = FastAPI(
    title="Autonomous Customer Churn Intelligence System",
    description="AI-powered customer churn prediction and analysis",
    version="1.0.0"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global state
pipeline = None
rag_system = None
agent_orchestrator = None
current_results = {}


# Data models
class PredictionRequest(BaseModel):
    data: List[Dict]


class ChurnResponse(BaseModel):
    status: str
    message: str
    results: Optional[Dict] = None
    predictions: Optional[Dict] = None


# Initialize components
def initialize_components():
    """Initialize ML pipeline, RAG system, and agents."""
    global pipeline, rag_system, agent_orchestrator
    
    pipeline = ChurnPipeline()
    rag_system = ChurnRAGSystem()
    agent_orchestrator = AgentOrchestrator(vector_store=rag_system.vector_store)


@app.on_event("startup")
async def startup_event():
    """Initialize components on startup."""
    initialize_components()


# API Endpoints
@app.get("/")
async def root():
    """Root endpoint."""
    return {
        "name": "Autonomous Customer Churn Intelligence System",
        "version": "1.0.0",
        "status": "running",
        "endpoints": {
            "upload": "/upload",
            "analyze": "/analyze",
            "predict": "/predict",
            "insights": "/insights",
            "recommendations": "/recommendations",
            "health": "/health"
        }
    }


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "components": {
            "ml_pipeline": "ready",
            "rag_system": "ready" if rag_system and rag_system.initialized else "not initialized",
            "agents": "ready"
        }
    }


@app.post("/upload")
async def upload_dataset(
    file: UploadFile = File(...),
    background_tasks: BackgroundTasks = None
) -> Dict[str, Any]:
    """
    Upload and analyze a customer dataset.
    Returns dataset info and column mapping.
    """
    global pipeline
    
    # Validate file type
    if not file.filename.endswith('.csv'):
        raise HTTPException(
            status_code=400,
            detail="Only CSV files are supported"
        )
    
    # Save uploaded file
    upload_dir = "/tmp/churn_data"
    os.makedirs(upload_dir, exist_ok=True)
    file_path = f"{upload_dir}/{uuid.uuid4()}_{file.filename}"
    
    with open(file_path, "wb") as f:
        content = await file.read()
        f.write(content)
    
    # Load and analyze dataset
    try:
        df = pd.read_csv(file_path)
    except Exception as e:
        raise HTTPException(
            status_code=400,
            detail=f"Error reading CSV file: {str(e)}"
        )
    
    # Analyze columns
    mapper = ColumnMapper()
    column_info = mapper.analyze_columns(df)
    mappings = mapper.map_columns(df)
    confidence = mapper.get_mapping_confidence()
    
    # Basic statistics
    stats = {
        "rows": len(df),
        "columns": len(df.columns),
        "missing_values": df.isnull().sum().to_dict(),
        "dtypes": df.dtypes.astype(str).to_dict()
    }
    
    return {
        "status": "success",
        "message": "Dataset uploaded and analyzed successfully",
        "dataset_info": {
            "filename": file.filename,
            "path": file_path,
            "rows": stats["rows"],
            "columns": stats["columns"]
        },
        "column_analysis": column_info,
        "column_mapping": mappings,
        "mapping_confidence": confidence,
        "statistics": stats
    }


@app.post("/analyze")
async def analyze_dataset(file_path: str) -> Dict[str, Any]:
    """
    Run complete analysis on the uploaded dataset.
    Executes ML pipeline and agent system.
    """
    global pipeline, rag_system, agent_orchestrator, current_results
    
    if not os.path.exists(file_path):
        raise HTTPException(
            status_code=404,
            detail="File not found. Please upload a dataset first."
        )
    
    # Load dataset
    try:
        df = pd.read_csv(file_path)
    except Exception as e:
        raise HTTPException(
            status_code=400,
            detail=f"Error reading file: {str(e)}"
        )
    
    # Run ML pipeline
    try:
        ml_results = pipeline.run(df)
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"ML pipeline error: {str(e)}"
        )
    
    if ml_results.get('status') == 'error':
        raise HTTPException(
            status_code=400,
            detail=ml_results.get('message', 'Pipeline error')
        )
    
    # Run agent system for insights and recommendations
    try:
        initial_state = {
            'dataset_path': file_path,
            'dataset_info': {'rows': len(df), 'columns': len(df.columns)},
            'ml_results': ml_results,
            'evaluation_results': ml_results.get('evaluation', {}),
            'status': 'starting'
        }
        
        agent_results = agent_orchestrator.run_with_ml_results(initial_state, ml_results)
    except Exception as e:
        # Continue without agent results if there's an error
        agent_results = {
            'insights': [],
            'recommendations': [],
            'confidence_score': 0.5
        }
    
    # Get RAG context
    try:
        rag_context = rag_system.get_insights_for_ml_results(ml_results)
    except:
        rag_context = {'domain_knowledge': '', 'retrieved_sources': []}
    
    # Store results
    current_results = {
        'ml_results': ml_results,
        'agent_results': agent_results,
        'rag_context': rag_context,
        'timestamp': datetime.now().isoformat()
    }
    
    return {
        "status": "success",
        "message": "Analysis completed successfully",
        "results": {
            "pipeline_status": ml_results.get('status'),
            "mappings": ml_results.get('mappings'),
            "preprocessing": ml_results.get('preprocessing'),
            "training": ml_results.get('training'),
            "evaluation": ml_results.get('evaluation'),
            "issues": ml_results.get('issues', []),
            "insights": agent_results.get('insights', []),
            "recommendations": agent_results.get('recommendations', []),
            "confidence_score": agent_results.get('confidence_score', 0.8),
            "domain_knowledge": rag_context.get('domain_knowledge', ''),
            "rag_sources": rag_context.get('retrieved_sources', [])
        }
    }


@app.post("/predict")
async def predict_churn(request: PredictionRequest) -> Dict[str, Any]:
    """
    Make predictions on new customer data.
    """
    global pipeline
    
    if pipeline is None:
        raise HTTPException(
            status_code=400,
            detail="No model trained. Please analyze a dataset first."
        )
    
    try:
        df = pd.DataFrame(request.data)
        predictions = pipeline.predict_new_data(df)
        
        return {
            "status": "success",
            "predictions": predictions,
            "summary": {
                "total_customers": len(predictions['predictions']),
                "high_risk": predictions['risk_segments'].count('high'),
                "medium_risk": predictions['risk_segments'].count('medium'),
                "low_risk": predictions['risk_segments'].count('low')
            }
        }
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction error: {str(e)}"
        )


@app.get("/insights")
async def get_insights() -> Dict[str, Any]:
    """
    Get detailed insights from the analysis.
    """
    global current_results
    
    if not current_results:
        raise HTTPException(
            status_code=400,
            detail="No analysis results available. Please analyze a dataset first."
        )
    
    ml_results = current_results.get('ml_results', {})
    agent_results = current_results.get('agent_results', {})
    
    return {
        "status": "success",
        "insights": {
            "key_churn_drivers": _extract_churn_drivers(ml_results),
            "risk_segments": _extract_risk_segments(ml_results),
            "model_performance": ml_results.get('evaluation', {}).get('metrics', {}),
            "agent_insights": agent_results.get('insights', []),
            "confidence": agent_results.get('confidence_score', 0.8)
        }
    }


@app.get("/recommendations")
async def get_recommendations() -> Dict[str, Any]:
    """
    Get actionable recommendations.
    """
    global current_results
    
    if not current_results:
        raise HTTPException(
            status_code=400,
            detail="No analysis results available. Please analyze a dataset first."
        )
    
    agent_results = current_results.get('agent_results', {})
    rag_context = current_results.get('rag_context', {})
    
    return {
        "status": "success",
        "recommendations": {
            "agent_recommendations": agent_results.get('recommendations', []),
            "domain_strategies": rag_context.get('domain_knowledge', ''),
            "priority_actions": _prioritize_recommendations(
                agent_results.get('recommendations', [])
            )
        }
    }


@app.get("/results")
async def get_all_results() -> Dict[str, Any]:
    """Get all analysis results."""
    global current_results
    
    if not current_results:
        raise HTTPException(
            status_code=400,
            detail="No analysis results available."
        )
    
    return {
        "status": "success",
        "results": current_results
    }


# Helper functions
def _extract_churn_drivers(ml_results: Dict) -> List[Dict]:
    """Extract key churn drivers from feature importance."""
    feature_importance = ml_results.get('training', {}).get('feature_importance', {})
    feature_names = ml_results.get('feature_names', [])
    
    if not feature_importance or not feature_names:
        return []
    
    top_features = feature_importance.get('top_features', [])[:10]
    
    drivers = []
    for idx, importance in top_features:
        if idx < len(feature_names):
            drivers.append({
                "feature": feature_names[idx],
                "importance": float(importance),
                "impact": "high" if importance > 0.1 else "medium" if importance > 0.05 else "low"
            })
    
    return drivers


def _extract_risk_segments(ml_results: Dict) -> Dict:
    """Extract risk segment information."""
    evaluation = ml_results.get('evaluation', {})
    churn_analysis = evaluation.get('churn_analysis', {})
    
    return {
        "actual_churn_rate": churn_analysis.get('actual_churn_rate', 0),
        "predicted_churn_rate": churn_analysis.get('predicted_churn_rate', 0),
        "risk_distribution": churn_analysis.get('risk_distribution', {})
    }


def _prioritize_recommendations(recommendations: List[Dict]) -> List[Dict]:
    """Prioritize recommendations by impact and urgency."""
    priority_map = {
        'high': 1,
        'medium': 2,
        'low': 3
    }
    
    sorted_recs = sorted(
        recommendations,
        key=lambda x: priority_map.get(x.get('priority', 'low'), 3)
    )
    
    return sorted_recs[:10]


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)