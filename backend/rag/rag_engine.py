"""
RAG (Retrieval-Augmented Generation) Layer
Uses FAISS vector database for domain-specific knowledge retrieval.
"""

import os
import json
from typing import List, Dict, Any, Optional
import numpy as np
from sentence_transformers import SentenceTransformer
import faiss
from langchain_openai import ChatOpenAI
from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain


# Domain knowledge base for customer churn
CHURN_KNOWLEDGE_BASE = [
    {
        "id": "1",
        "topic": "churn_prediction_best_practices",
        "content": """Best practices for customer churn prediction:
1. Use ensemble methods (Random Forest, XGBoost) for better performance
2. Handle class imbalance using SMOTE or class weights
3. Perform proper feature engineering (encoding, scaling)
4. Use cross-validation to avoid overfitting
5. Focus on interpretable models for business insights
6. Regularly retrain models with new data
7. Monitor model drift and performance degradation""",
        "category": "best_practices"
    },
    {
        "id": "2",
        "topic": "retention_strategies",
        "content": """Effective customer retention strategies:
1. Personalized offers based on customer behavior and preferences
2. Proactive outreach to at-risk customers before they churn
3. Loyalty programs with meaningful rewards
4. Excellent customer service and quick issue resolution
5. Regular communication through preferred channels
6. Customer education and onboarding programs
7. Feedback loops to understand pain points
8. Competitive pricing and value demonstration""",
        "category": "retention"
    },
    {
        "id": "3",
        "topic": "key_churn_drivers",
        "content": """Common key drivers of customer churn:
1. Poor product-market fit or unmet expectations
2. Bad customer service experiences
3. Price sensitivity and competitor pricing
4. Lack of engagement or value perception
5. Product issues, bugs, or reliability problems
6. Changes in customer needs or circumstances
7. Inadequate onboarding or product education
8. Competitive alternatives in the market""",
        "category": "drivers"
    },
    {
        "id": "4",
        "topic": "customer_segmentation",
        "content": """Customer segmentation for churn analysis:
1. High-risk: Recent decline in usage, complaints, or issues
2. At-risk: Long tenure but showing warning signs
3. Stable: Engaged customers with consistent usage
4. Champions: Highly satisfied, low churn probability
5. Churned: Customers who have already left
Focus retention efforts on high-risk and at-risk segments.""",
        "category": "segmentation"
    },
    {
        "id": "5",
        "topic": "early_warning_signs",
        "content": """Early warning signs of customer churn:
1. Decreased usage or engagement metrics
2. Reduced purchase frequency or order value
3. Increased support tickets or complaints
4. Negative feedback or low NPS scores
5. Cancellation requests or downgrade inquiries
6. Missing scheduled payments or subscriptions
7. Social media complaints or negative reviews
8. Competitor research or product comparisons""",
        "category": "warning_signs"
    },
    {
        "id": "6",
        "topic": "win_back_strategies",
        "content": """Win-back strategies for churned customers:
1. Personalized apology and acknowledgment
2. Special offers or discounts to return
3. Improved product or service based on feedback
4. Exclusive access to new features
5. Loyalty rewards or points restoration
6. Direct communication from executive team
7. Survey to understand reasons for leaving
8. Follow-up after initial win-back period""",
        "category": "win_back"
    },
    {
        "id": "7",
        "topic": "metrics_and_kpis",
        "content": """Key metrics for churn analysis:
1. Churn Rate: Percentage of customers leaving in a period
2. Customer Lifetime Value (CLV): Total revenue expected
3. Retention Rate: Inverse of churn rate
4. Net Promoter Score (NPS): Customer satisfaction indicator
5. Customer Health Score: Composite metric of engagement
6. Time to Churn: Average time from signup to churn
7. Churn by Segment: Analysis across customer groups
8. Revenue Churn: Lost revenue from churned customers""",
        "category": "metrics"
    },
    {
        "id": "8",
        "topic": "prevention_programs",
        "content": """Churn prevention programs:
1. Customer success management and regular check-ins
2. Proactive health monitoring and alerts
3. Personalized engagement campaigns
4. Early intervention triggers based on behavior
5. Customer advisory boards for feedback
6. Regular product updates and improvements
7. Transparent communication about changes
8. Competitive intelligence and response teams""",
        "category": "prevention"
    }
]


class VectorStore:
    """FAISS-based vector store for semantic search."""
    
    def __init__(self, embedding_model: str = "all-MiniLM-L6-v2"):
        self.embedding_model = SentenceTransformer(embedding_model)
        self.index = None
        self.documents = []
        self.embeddings = None
    
    def add_documents(self, documents: List[Dict]):
        """Add documents to the vector store."""
        self.documents = documents
        texts = [doc.get('content', '') for doc in documents]
        
        # Generate embeddings
        self.embeddings = self.embedding_model.encode(texts, show_progress_bar=True)
        
        # Create FAISS index
        dimension = self.embeddings.shape[1]
        self.index = faiss.IndexFlatL2(dimension)
        self.index.add(self.embeddings)
    
    def similarity_search(self, query: str, k: int = 5) -> List[Dict]:
        """Search for similar documents."""
        if self.index is None:
            return []
        
        # Encode query
        query_embedding = self.embedding_model.encode([query])
        
        # Search
        distances, indices = self.index.search(query_embedding, k)
        
        # Return results
        results = []
        for i, idx in enumerate(indices[0]):
            if idx < len(self.documents):
                results.append({
                    'document': self.documents[idx],
                    'distance': float(distances[0][i]),
                    'rank': i + 1
                })
        
        return results
    
    def save(self, path: str):
        """Save the vector store to disk."""
        faiss.write_index(self.index, f"{path}/faiss.index")
        
        # Save documents
        with open(f"{path}/documents.json", 'w') as f:
            json.dump(self.documents, f)
    
    def load(self, path: str):
        """Load the vector store from disk."""
        self.index = faiss.read_index(f"{path}/faiss.index")
        
        with open(f"{path}/documents.json", 'r') as f:
            self.documents = json.load(f)


class RAGEngine:
    """Retrieval-Augmented Generation engine for churn insights."""
    
    def __init__(self, vector_store: VectorStore = None, llm: ChatOpenAI = None):
        self.vector_store = vector_store or self._initialize_vector_store()
        self.llm = llm or ChatOpenAI(model="gpt-4", temperature=0.7)
        self._initialize_knowledge_base()
    
    def _initialize_vector_store(self) -> VectorStore:
        """Initialize the vector store."""
        store = VectorStore()
        store.add_documents(CHURN_KNOWLEDGE_BASE)
        return store
    
    def _initialize_knowledge_base(self):
        """Initialize the knowledge base if not already done."""
        if not self.vector_store.documents:
            self.vector_store.add_documents(CHURN_KNOWLEDGE_BASE)
    
    def retrieve(self, query: str, k: int = 5) -> List[Dict]:
        """Retrieve relevant documents for a query."""
        results = self.vector_store.similarity_search(query, k)
        return results
    
    def generate(self, query: str, context: List[Dict], 
                 prompt_template: str = None) -> str:
        """Generate response using retrieved context."""
        
        if prompt_template is None:
            prompt_template = """You are a customer churn expert assistant. 
Use the following context to answer the question.

Context:
{context}

Question: {question}

Provide a detailed, actionable response based on the context and your expertise."""
        
        # Build context string
        context_str = "\n\n".join([
            f"[{r['document'].get('topic', 'Unknown')}]: {r['document'].get('content', '')}"
            for r in context
        ])
        
        # Create prompt
        prompt = prompt_template.format(context=context_str, question=query)
        
        # Generate response
        response = self.llm.invoke(prompt)
        return response.content
    
    def query(self, query: str, k: int = 5) -> Dict[str, Any]:
        """Complete RAG query: retrieve and generate."""
        # Retrieve
        retrieved = self.retrieve(query, k)
        
        # Generate
        generated = self.generate(query, retrieved)
        
        return {
            'query': query,
            'retrieved_documents': retrieved,
            'generated_response': generated
        }
    
    def get_churn_insights(self, ml_results: Dict) -> Dict[str, Any]:
        """Get domain-specific insights based on ML results."""
        
        # Create query from ML results
        best_model = ml_results.get('best_model', '')
        top_features = ml_results.get('feature_importance', {}).get('top_features', [])
        
        query = f"churn prediction {best_model} retention strategies feature importance"
        
        # Retrieve relevant knowledge
        results = self.query(query, k=5)
        
        return {
            'domain_knowledge': results['generated_response'],
            'retrieved_sources': [
                {
                    'topic': r['document'].get('topic'),
                    'category': r['document'].get('category'),
                    'relevance': 1 / (1 + r['distance'])
                }
                for r in results['retrieved_documents']
            ]
        }
    
    def get_recommendations_context(self, insights: List[str], 
                                    evaluation: Dict) -> Dict[str, Any]:
        """Get context for generating recommendations."""
        
        query = f"retention strategies {insights[0] if insights else 'customer churn'}"
        results = self.query(query, k=5)
        
        return {
            'retention_strategies': results['generated_response'],
            'sources': [
                r['document'].get('topic') 
                for r in results['retrieved_documents']
            ]
        }


class ChurnRAGSystem:
    """Complete RAG system for customer churn intelligence."""
    
    def __init__(self):
        self.engine = RAGEngine()
        self.initialized = True
    
    def initialize_with_custom_knowledge(self, knowledge_base: List[Dict]):
        """Initialize with custom knowledge base."""
        store = VectorStore()
        store.add_documents(knowledge_base)
        self.engine = RAGEngine(vector_store=store)
        self.initialized = True
    
    def query(self, question: str) -> Dict[str, Any]:
        """Query the RAG system."""
        return self.engine.query(question)
    
    def get_insights_for_ml_results(self, ml_results: Dict) -> Dict[str, Any]:
        """Get insights based on ML results."""
        return self.engine.get_churn_insights(ml_results)
    
    def get_recommendation_context(self, insights: List[str], 
                                   evaluation: Dict) -> Dict[str, Any]:
        """Get context for recommendations."""
        return self.engine.get_recommendations_context(insights, evaluation)