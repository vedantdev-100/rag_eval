import json
import os
from dotenv import load_dotenv
from deepeval import evaluate
from deepeval.test_case import LLMTestCase
from deepeval.metrics import ContextualRecallMetric, ContextualPrecisionMetric
from deepeval.models import LiteLLMModel
from src.retriever import build_retriever
from deepeval.evaluate import AsyncConfig

load_dotenv()

GOLDEN_PATH = "goldens/retriever_goldens.json"
THRESHOLD = 0.7

# --- Judge model: Groq's gpt-oss-20b via LiteLLM ---
# JUDGE_MODEL_NAME = "groq/openai/gpt-oss-20b"
JUDGE_MODEL_NAME = "groq/groq/compound"

judge_model = LiteLLMModel(
    model=JUDGE_MODEL_NAME,
    api_key=os.environ["GROQ_API_KEY"],
    temperature=0,
)

# 1. LOAD the golden set --- the fixed, human-authored truth
with open(GOLDEN_PATH) as f:
    goldens = json.load(f)

# 2. RUN THE RETRIEVER on each question to fill retrieval_context,
#    then build one test case per golden.
retriever = build_retriever()
test_cases = []
for g in goldens:
    retrieved = retriever.invoke(g["query"])
    retrieval_context = [doc.page_content for doc in retrieved]
    test_cases.append(
        LLMTestCase(
            input=g["query"],
            expected_output=g["ideal_answer"],
            retrieval_context=retrieval_context,
            actual_output="(generator not evaluated in this run)",
        )
    )

# 3. THE METRICS --- recall (did we miss?) and precision (ranked well?)
metrics = [
    ContextualRecallMetric(threshold=THRESHOLD, model=judge_model, include_reason=True),
    ContextualPrecisionMetric(threshold=THRESHOLD, model=judge_model, include_reason=True),
]

# 4. EVALUATE --- every metric on every case, batched + parallel, with a printed report
evaluate(
    test_cases=test_cases,
    metrics=metrics,
    async_config=AsyncConfig(
        max_concurrent=1,     # only 1 test case's judge calls in flight at a time
        throttle_value=5,     # wait 5s between dispatching each test case
    ),
    hyperparameters={
        "retriever": "base_k5",          # vs "reranked" when you swap it in
        "embedding_model": "text-embedding-3-small",
        "chunk_size": 1000,
        "chunk_overlap": 150,
        "top_k": 5,
        "judge_model": JUDGE_MODEL_NAME,
        "golden_set": GOLDEN_PATH,
    },
)