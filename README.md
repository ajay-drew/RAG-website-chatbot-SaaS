# DIY Web Crawler RAG SaaS

A complete RAG (Retrieval-Augmented Generation) SaaS application that crawls websites, creates embeddings, and provides intelligent search capabilities.

## 🚀 Features

- **Web Crawling**: Respects robots.txt, uses Selenium for JavaScript-heavy sites
- **Intelligent Embeddings**: Uses sentence-transformers for semantic search
- **User Management**: Supabase authentication and metadata tracking
- **Usage Limits**: Redis-based monthly site limits (5 sites/month)
- **Processing**: Synchronous ingestion via FastAPI endpoints (no Celery required)
- **Modern UI**: Streamlit dashboard for easy interaction
- **MLOps**: MLflow for experiment tracking, DVC for data versioning
- **Production Ready**: Docker containerization, CI/CD pipeline

## 📁 Project Structure

```
rag-saas-diy/
├── src/                    # Backend code
│   ├── supabase_client.py  # User auth & metadata
│   ├── redis_client.py     # Usage tracking
│   ├── utils.py           # Robots.txt checker
│   ├── crawler.py         # Web crawler
│   ├── embedding.py       # FAISS embeddings
│   ├── retrieval.py       # Search system
│   ├── ingestion.py       # Synchronous ingestion helpers
│   ├── main.py            # FastAPI backend
│   ├── mlflow_logger.py   # Experiment tracking
│   └── dvc_pipeline.py    # Data versioning
├── frontend/              # Streamlit dashboard
│   └── dashboard.py
├── tests/                 # Test suite
│   └── test_flow.py
├── data/                  # FAISS indexes
├── mlruns/               # MLflow logs
├── requirements.txt      # Dependencies
├── Dockerfile           # Container config
└── .github/workflows/   # CI/CD pipeline
```

## 🛠️ Installation

### Prerequisites

- Python 3.10+
- Redis server
- Supabase account
- Chrome browser (for Selenium)

### Local Development

1. **Clone the repository**
   ```bash
   git clone <your-repo-url>
   cd rag-saas-diy
   ```

2. **Create virtual environment**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Set up environment variables**
   ```bash
   cp .env.example .env
   # Edit .env with your credentials
   ```

5. **Initialize services**
   ```bash
# Start Redis (if not running)
redis-server
  
# Start FastAPI backend
uvicorn src.main:app --reload --port 1141
  
# Start Streamlit frontend
streamlit run frontend/dashboard.py
   ```

## 🔧 Configuration

### Environment Variables

Create a `.env` file with the following variables:

```bash
# Supabase
SUPABASE_URL=your_supabase_url
SUPABASE_KEY=your_supabase_key
SUPABASE_SCHEMA=public

# Redis
REDIS_URL=redis://localhost:6379

# MLflow
MLFLOW_TRACKING_URI=mlruns

# API
API_BASE_URL=http://localhost:1141
API_KEY=your_api_key
```

### Supabase Setup

1. Create a new project at [supabase.com](https://supabase.com)
2. Get your project URL and API key
3. The application will automatically create required tables

### Redis Setup

1. Install Redis locally or use a cloud service like Upstash
2. Update `REDIS_URL` in your `.env` file

## 🚀 Usage

### 1. Web Interface (Streamlit)

Access the dashboard at `http://localhost:8501`

- **Overview**: View usage statistics and knowledge base info
- **Ingest URLs**: Crawl websites and create embeddings
- **Query Knowledge**: Search your knowledge base
- **Task Status**: Monitor crawling progress
- **User Stats**: View detailed usage metrics

### 2. API Endpoints

#### Authentication
```bash
# Get JWT token
curl -X POST "http://localhost:1141/auth/login" \
  -H "Content-Type: application/json" \
  -d '{"email": "user@example.com", "password": "password"}'
```

#### Ingest URLs
```bash
curl -X POST "http://localhost:1141/ingest" \
  -H "Authorization: Bearer YOUR_JWT_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"urls": ["https://example.com"]}'
```

#### Query Knowledge
```bash
curl -X POST "http://localhost:1141/query" \
  -H "Authorization: Bearer YOUR_JWT_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"query": "What is machine learning?", "k": 5}'
```

### 3. Programmatic Usage

```python
from src.embedding import process_urls_to_embeddings
from src.retrieval import search_user_knowledge

# Crawl and embed URLs
store = process_urls_to_embeddings(
    urls=["https://example.com"],
    user_id="user123"
)

# Search knowledge base
results = await search_user_knowledge(
    user_id="user123",
    query="What is machine learning?",
    k=5
)
```

## 🧪 Testing

Run the test suite:

```bash
# Run all tests
pytest tests/ -v

# Run with coverage
pytest tests/ --cov=src --cov-report=html

# Run specific test
pytest tests/test_flow.py::TestCrawler -v
```

## 🐳 Docker Deployment

### Build and run with Docker

```bash
# Build image
docker build -t rag-saas .

# Run container
docker run -p 1141:1141 -p 8501:8501 \
  -e SUPABASE_URL=your_url \
  -e SUPABASE_KEY=your_key \
  -e REDIS_URL=your_redis_url \
  rag-saas
```

### Docker Compose

```yaml
version: '3.8'
services:
  app:
    build: .
    ports:
      - "1141:1141"
      - "8501:8501"
    environment:
      - SUPABASE_URL=${SUPABASE_URL}
      - SUPABASE_KEY=${SUPABASE_KEY}
      - REDIS_URL=redis://redis:6379
    depends_on:
      - redis
  
  redis:
    image: redis:7
    ports:
      - "6379:6379"
```

## 📊 Monitoring

### MLflow Dashboard

Access experiment tracking at `http://localhost:5000`

- View crawling metrics
- Monitor embedding performance
- Track query patterns
- Compare model versions

### Logs

- **Application logs**: Check console output
- **MLflow logs**: Track experiments in `mlruns/`

## 🔒 Security

- JWT-based authentication
- Rate limiting via Redis
- Input validation and sanitization
- Robots.txt compliance
- Secure environment variable handling

## 🚀 Production Deployment

### Cloud Platforms

1. **Render**: Deploy with Docker
2. **Railway**: One-click deployment
3. **AWS/GCP/Azure**: Container services
4. **Heroku**: With buildpacks

### Environment Setup

1. Set up production databases (Supabase, Redis)
2. Configure environment variables
3. Set up monitoring and logging
4. Configure CI/CD pipeline
5. Set up domain and SSL

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests
5. Submit a pull request

## 📝 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🆘 Support

- **Documentation**: Check this README
- **Issues**: Create a GitHub issue
- **Discussions**: Use GitHub Discussions

## 🎯 Roadmap

- [ ] Multi-language support
- [ ] Advanced analytics
- [ ] Team collaboration features
- [ ] API rate limiting
- [ ] Custom model training
- [ ] Real-time notifications
- [ ] Mobile app
- [ ] Enterprise features

---

**Built with ❤️ for the RAG community**
