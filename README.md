# 📉 ChurnSense: Autonomous Customer Churn Intelligence System

A full-stack AI-powered web application that combines machine learning, multi-agent orchestration, and retrieval-augmented generation (RAG) to analyze customer datasets and generate accurate predictions, insights, and actionable business recommendations.

## Features

### Backend
- **ML Pipeline**: Complete data science pipeline using Pandas, Scikit-learn, and XGBoost
  - Data preprocessing and feature engineering
  - Multiple model training (Logistic Regression, Random Forest, XGBoost)
  - Hyperparameter tuning with GridSearchCV
  - Model evaluation (F1-score, ROC-AUC)
  - Feature importance analysis

- **Multi-Agent System**: LangGraph-based orchestration with 8 specialized agents
  - Planner Agent: Schema mapping and pipeline planning
  - Data Agent: Preprocessing and feature engineering
  - EDA Agent: Statistical analysis
  - ML Agent: Model training and evaluation
  - Insight Agent: Result interpretation
  - RAG Agent: Domain knowledge retrieval
  - Recommendation Agent: Business action generation
  - Critic Agent: Output validation

- **RAG Layer**: FAISS vector database with domain-specific knowledge
  - Churn prediction best practices
  - Retention strategies
  - Key churn drivers
  - Customer segmentation
  - Win-back strategies

### Frontend
- React dashboard with Chakra UI
- Interactive data upload
- Real-time analysis progress
- Model performance visualizations (Recharts)
- Churn insights and recommendations
- Risk segmentation display

## Tech Stack

### Backend
- Python 3.9+
- FastAPI
- Pandas, NumPy, Scikit-learn, XGBoost
- LangGraph, LangChain
- FAISS, Sentence Transformers
- OpenAI API

### Frontend
- React 18
- TypeScript
- Vite
- Chakra UI
- Recharts
- Axios

## Getting Started

### Prerequisites
- Python 3.9+
- Node.js 18+
- OpenAI API key

### Installation

1. **Backend Setup**
```bash
cd backend
pip install -r requirements.txt
```

2. **Frontend Setup**
```bash
cd frontend
npm install
```

### Running the Application

1. **Start Backend**
```bash
cd backend
python main.py
# Or: uvicorn main:app --reload
```

2. **Start Frontend**
```bash
cd frontend
npm run dev
```

3. **Access the Dashboard**
Open http://localhost:3000 in your browser.

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | Root endpoint |
| `/health` | GET | Health check |
| `/upload` | POST | Upload CSV dataset |
| `/analyze` | POST | Run complete analysis |
| `/predict` | POST | Make predictions |
| `/insights` | GET | Get detailed insights |
| `/recommendations` | GET | Get recommendations |
| `/results` | GET | Get all results |

## Usage

1. **Upload Dataset**: Click "Browse Files" to select a CSV file with customer data
2. **Analyze**: Click "Start Complete Analysis" to run the ML pipeline and agent system
3. **View Results**: Explore model performance, visualizations, and insights
4. **Get Recommendations**: Review actionable business recommendations

## Dataset Format

The system expects a CSV file with customer data. It automatically detects:
- Target column (churn indicator)
- ID column (customer identifier)
- Numeric features
- Categorical features

Supported column names:
- Target: `churn`, `churned`, `customer_churn`, `churn_flag`, `is_churned`
- ID: `customer_id`, `id`, `customerid`, `account_id`
- Features: `tenure`, `age`, `income`, `balance`, `gender`, `plan_type`, etc.

## Project Structure

```
project/
├── backend/
│   ├── agents/
│   │   └── orchestration.py    # Multi-agent system
│   ├── ml_pipeline/
│   │   └── pipeline.py         # ML pipeline
│   ├── rag/
│   │   └── rag_engine.py       # RAG system
│   ├── main.py                 # FastAPI app
│   └── requirements.txt
├── frontend/
│   ├── src/
│   │   ├── App.tsx             # Main React component
│   │   └── main.tsx            # Entry point
│   ├── package.json
│   └── vite.config.ts
└── README.md
```

## Environment Variables

Copy `backend/.env.example` to `backend/.env` and add your own key:
```env
OPENAI_API_KEY=your_api_key_here
```

## License

MIT