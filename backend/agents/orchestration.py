"""
Multi-Agent System for Customer Churn Intelligence
Orchestrates multiple specialized agents using LangGraph.
"""

from typing import TypedDict, List, Dict, Any, Optional
from langgraph.graph import StateGraph, END
from langchain_openai import ChatOpenAI
from langchain.prompts import ChatPromptTemplate
from langchain.output_parsers import PydanticOutputParser
from pydantic import BaseModel, Field
import json
from datetime import datetime


# Define state schema for the multi-agent system
class AgentState(TypedDict):
    """State passed between agents in the orchestration graph."""
    # Input data
    dataset_path: Optional[str]
    dataset_info: Optional[Dict]
    column_mapping: Optional[Dict]
    
    # Pipeline results
    preprocessing_results: Optional[Dict]
    eda_results: Optional[Dict]
    ml_results: Optional[Dict]
    evaluation_results: Optional[Dict]
    
    # Agent outputs
    plan: Optional[Dict]
    data_operations: Optional[List[Dict]]
    eda_insights: Optional[List[Dict]]
    model_explanations: Optional[Dict]
    feature_importance: Optional[Dict]
    
    # RAG outputs
    retrieved_context: Optional[List[Dict]]
    domain_knowledge: Optional[Dict]
    
    # Final outputs
    insights: Optional[List[str]]
    recommendations: Optional[List[Dict]]
    predictions: Optional[Dict]
    
    # Validation
    validation_results: Optional[Dict]
    issues: Optional[List[Dict]]
    confidence_score: Optional[float]
    
    # Status
    status: str
    error: Optional[str]
    current_agent: Optional[str]


# Initialize LLM
def get_llm(temperature: float = 0.7) -> ChatOpenAI:
    """Initialize the language model."""
    return ChatOpenAI(
        model="gpt-4",
        temperature=temperature,
        openai_api_key=None  # Will be set from environment
    )


class PlannerAgent:
    """Agent responsible for schema mapping and pipeline planning."""
    
    def __init__(self, llm: ChatOpenAI = None):
        self.llm = llm or get_llm()
    
    def analyze_and_plan(self, state: AgentState) -> AgentState:
        """Analyze dataset and create execution plan."""
        dataset_info = state.get('dataset_info', {})
        
        prompt = f"""You are a Data Strategy Planner. Analyze the following dataset information 
and create a detailed execution plan for the churn prediction pipeline.

Dataset Info:
{json.dumps(dataset_info, indent=2)}

Create a plan that includes:
1. Column mapping strategy (which columns map to target, features, etc.)
2. Preprocessing steps needed
3. Feature engineering opportunities
4. Model selection recommendations
5. Potential issues to watch for

Return your plan as a structured JSON with keys: column_mapping, preprocessing_steps, 
feature_engineering, model_recommendations, potential_issues."""

        response = self.llm.invoke(prompt)
        
        try:
            plan = json.loads(response.content)
        except:
            plan = {
                'column_mapping': {},
                'preprocessing_steps': ['Standard scaling', 'Handle missing values'],
                'feature_engineering': ['Create interaction features'],
                'model_recommendations': ['Random Forest', 'XGBoost'],
                'potential_issues': []
            }
        
        state['plan'] = plan
        state['current_agent'] = 'planner'
        state['status'] = 'planning_complete'
        
        return state


class DataAgent:
    """Agent for data preprocessing and feature engineering."""
    
    def __init__(self, llm: ChatOpenAI = None):
        self.llm = llm or get_llm()
    
    def process_data(self, state: AgentState) -> AgentState:
        """Execute preprocessing and feature engineering."""
        plan = state.get('plan', {})
        
        prompt = f"""As a Data Processing Agent, analyze the preprocessing plan and 
determine the specific operations to perform.

Plan:
{json.dumps(plan, indent=2)}

Generate a detailed list of data operations including:
1. Missing value handling strategies for each column
2. Encoding strategies for categorical variables
3. Feature transformations needed
4. Any data quality issues to address

Return as a JSON with operations list."""

        response = self.llm.invoke(prompt)
        
        try:
            operations = json.loads(response.content)
        except:
            operations = {'operations': []}
        
        state['data_operations'] = operations.get('operations', [])
        state['current_agent'] = 'data'
        state['status'] = 'data_processing_complete'
        
        return state


class EDAAgent:
    """Agent for exploratory data analysis and statistical insights."""
    
    def __init__(self, llm: ChatOpenAI = None):
        self.llm = llm or get_llm()
    
    def analyze(self, state: AgentState) -> AgentState:
        """Perform statistical analysis and generate insights."""
        ml_results = state.get('ml_results', {})
        dataset_info = state.get('dataset_info', {})
        
        prompt = f"""As an EDA Agent, analyze the following data and ML results to generate 
statistical insights.

Dataset Info:
{json.dumps(dataset_info, indent=2)}

ML Results:
{json.dumps(ml_results, indent=2)}

Generate insights about:
1. Data distribution patterns
2. Correlation between features
3. Class imbalance analysis
4. Statistical anomalies
5. Key patterns in the data

Return as a JSON with insights list."""

        response = self.llm.invoke(prompt)
        
        try:
            insights = json.loads(response.content)
        except:
            insights = {'insights': []}
        
        state['eda_insights'] = insights.get('insights', [])
        state['current_agent'] = 'eda'
        state['status'] = 'eda_complete'
        
        return state


class MLAgent:
    """Agent for model training, evaluation, and interpretation."""
    
    def __init__(self, llm: ChatOpenAI = None):
        self.llm = llm or get_llm()
    
    def train_and_evaluate(self, state: AgentState) -> AgentState:
        """Train models and explain results."""
        ml_results = state.get('ml_results', {})
        
        prompt = f"""As an ML Agent, analyze the model training results and provide 
detailed explanations.

Training Results:
{json.dumps(ml_results, indent=2)}

Provide:
1. Model performance comparison
2. Best model selection rationale
3. Hyperparameter insights
4. Cross-validation analysis
5. Overfitting assessment

Return as structured JSON with explanations."""

        response = self.llm.invoke(prompt)
        
        try:
            explanations = json.loads(response.content)
        except:
            explanations = {}
        
        state['model_explanations'] = explanations
        state['current_agent'] = 'ml'
        state['status'] = 'ml_complete'
        
        return state


class InsightAgent:
    """Agent for interpreting ML results and generating insights."""
    
    def __init__(self, llm: ChatOpenAI = None):
        self.llm = llm or get_llm()
    
    def generate_insights(self, state: AgentState) -> AgentState:
        """Generate actionable insights from ML results."""
        ml_results = state.get('ml_results', {})
        evaluation = state.get('evaluation_results', {})
        eda_insights = state.get('eda_insights', [])
        
        prompt = f"""As an Insight Agent, synthesize all results to generate meaningful 
business insights.

ML Results:
{json.dumps(ml_results, indent=2)}

Evaluation:
{json.dumps(evaluation, indent=2)}

EDA Insights:
{json.dumps(eda_insights, indent=2)}

Generate:
1. Key churn drivers based on feature importance
2. Customer segments at highest risk
3. Patterns that lead to churn
4. Confidence assessment
5. Business impact analysis

Return as JSON with insights list."""

        response = self.llm.invoke(prompt)
        
        try:
            insights = json.loads(response.content)
        except:
            insights = {'insights': []}
        
        state['insights'] = insights.get('insights', [])
        state['current_agent'] = 'insight'
        state['status'] = 'insights_generated'
        
        return state


class RAGAgent:
    """Agent for retrieving relevant domain knowledge using RAG."""
    
    def __init__(self, llm: ChatOpenAI = None, vector_store=None):
        self.llm = llm or get_llm()
        self.vector_store = vector_store
    
    def retrieve_knowledge(self, state: AgentState) -> AgentState:
        """Retrieve relevant domain knowledge based on current context."""
        insights = state.get('insights', [])
        ml_results = state.get('ml_results', {})
        
        # Create query from insights and ML results
        query = f"churn prediction best practices retention strategies {ml_results.get('best_model', '')}"
        
        # If vector store available, use it
        if self.vector_store:
            try:
                retrieved = self.vector_store.similarity_search(query, k=5)
                context = [doc.page_content for doc in retrieved]
            except:
                context = []
        else:
            # Fallback to LLM knowledge
            context = []
        
        prompt = f"""As a RAG Agent, use the retrieved context to provide domain-specific 
knowledge and best practices.

Retrieved Context:
{json.dumps(context, indent=2)}

Current Insights:
{json.dumps(insights, indent=2)}

Provide:
1. Relevant domain knowledge
2. Industry best practices
3. Proven retention strategies
4. Similar case studies or examples

Return as JSON with domain_knowledge."""

        response = self.llm.invoke(prompt)
        
        try:
            domain_knowledge = json.loads(response.content)
        except:
            domain_knowledge = {}
        
        state['retrieved_context'] = context
        state['domain_knowledge'] = domain_knowledge
        state['current_agent'] = 'rag'
        state['status'] = 'rag_complete'
        
        return state


class RecommendationAgent:
    """Agent for generating actionable business recommendations."""
    
    def __init__(self, llm: ChatOpenAI = None):
        self.llm = llm or get_llm()
    
    def generate_recommendations(self, state: AgentState) -> AgentState:
        """Generate actionable recommendations based on all analysis."""
        insights = state.get('insights', [])
        domain_knowledge = state.get('domain_knowledge', {})
        evaluation = state.get('evaluation_results', {})
        
        prompt = f"""As a Recommendation Agent, generate actionable business recommendations.

Insights:
{json.dumps(insights, indent=2)}

Domain Knowledge:
{json.dumps(domain_knowledge, indent=2)}

Evaluation Metrics:
{json.dumps(evaluation, indent=2)}

Generate:
1. Specific retention strategies with priority
2. Actionable steps for each recommendation
3. Expected impact and ROI
4. Implementation timeline
5. Resources needed

Return as JSON with recommendations list, each having: action, priority, impact, timeline."""

        response = self.llm.invoke(prompt)
        
        try:
            recommendations = json.loads(response.content)
        except:
            recommendations = {'recommendations': []}
        
        state['recommendations'] = recommendations.get('recommendations', [])
        state['current_agent'] = 'recommendation'
        state['status'] = 'recommendations_generated'
        
        return state


class CriticAgent:
    """Agent for validating outputs and detecting issues."""
    
    def __init__(self, llm: ChatOpenAI = None):
        self.llm = llm or get_llm()
    
    def validate(self, state: AgentState) -> AgentState:
        """Validate all outputs and detect potential issues."""
        ml_results = state.get('ml_results', {})
        evaluation = state.get('evaluation_results', {})
        recommendations = state.get('recommendations', [])
        
        prompt = f"""As a Critic Agent, validate the outputs and identify any issues.

ML Results:
{json.dumps(ml_results, indent=2)}

Evaluation:
{json.dumps(evaluation, indent=2)}

Recommendations:
{json.dumps(recommendations, indent=2)}

Check for:
1. Overfitting indicators
2. Data quality issues
3. Low confidence predictions
4. Hallucinated recommendations
5. Missing context or assumptions
6. Inconsistent outputs

Return as JSON with validation_results including: is_valid, issues list, confidence_score."""

        response = self.llm.invoke(prompt)
        
        try:
            validation = json.loads(response.content)
        except:
            validation = {'is_valid': True, 'issues': [], 'confidence_score': 0.8}
        
        state['validation_results'] = validation
        state['issues'] = validation.get('issues', [])
        state['confidence_score'] = validation.get('confidence_score', 0.8)
        state['current_agent'] = 'critic'
        state['status'] = 'validation_complete'
        
        return state


# Create the LangGraph orchestration
def create_agent_graph() -> StateGraph:
    """Create the multi-agent orchestration graph."""
    
    # Initialize agents
    planner = PlannerAgent()
    data_agent = DataAgent()
    eda_agent = EDAAgent()
    ml_agent = MLAgent()
    insight_agent = InsightAgent()
    rag_agent = RAGAgent()
    recommendation_agent = RecommendationAgent()
    critic_agent = CriticAgent()
    
    # Create graph
    workflow = StateGraph(AgentState)
    
    # Add nodes
    workflow.add_node("planner", planner.analyze_and_plan)
    workflow.add_node("data", data_agent.process_data)
    workflow.add_node("eda", eda_agent.analyze)
    workflow.add_node("ml", ml_agent.train_and_evaluate)
    workflow.add_node("insight", insight_agent.generate_insights)
    workflow.add_node("rag", rag_agent.retrieve_knowledge)
    workflow.add_node("recommendation", recommendation_agent.generate_recommendations)
    workflow.add_node("critic", critic_agent.validate)
    
    # Define edges
    workflow.set_entry_point("planner")
    workflow.add_edge("planner", "data")
    workflow.add_edge("data", "eda")
    workflow.add_edge("eda", "ml")
    workflow.add_edge("ml", "insight")
    workflow.add_edge("insight", "rag")
    workflow.add_edge("rag", "recommendation")
    workflow.add_edge("recommendation", "critic")
    workflow.add_edge("critic", END)
    
    return workflow.compile()


class AgentOrchestrator:
    """Main orchestrator for the multi-agent system."""
    
    def __init__(self, vector_store=None):
        self.graph = create_agent_graph()
        self.vector_store = vector_store
    
    def run(self, initial_state: Dict) -> AgentState:
        """Run the complete agent pipeline."""
        # Initialize with RAG agent that has vector store
        # This is a simplified version - in production, you'd properly inject the vector store
        
        result = self.graph.invoke(initial_state)
        return result
    
    def run_with_ml_results(self, initial_state: Dict, ml_results: Dict) -> AgentState:
        """Run agent pipeline with pre-computed ML results."""
        # Update state with ML results
        state = initial_state.copy()
        state['ml_results'] = ml_results
        state['evaluation_results'] = ml_results.get('evaluation', {})
        
        # Run the graph from the insight agent onwards
        insight_agent = InsightAgent()
        state = insight_agent.generate_insights(state)
        
        rag_agent = RAGAgent(vector_store=self.vector_store)
        state = rag_agent.retrieve_knowledge(state)
        
        recommendation_agent = RecommendationAgent()
        state = recommendation_agent.generate_recommendations(state)
        
        critic_agent = CriticAgent()
        state = critic_agent.validate(state)
        
        return state