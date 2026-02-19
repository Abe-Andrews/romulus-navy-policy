import json
import pytest
import os
from openai import OpenAI

# Import your Flask app
from rag import app 

client = OpenAI()

def evaluate_response(question, expected, actual):
    """
    Asks GPT-4o to classify the response mode and check accuracy.
    Returns: dict with 'mode', 'is_accurate', and 'reason'
    """
    prompt = f"""
    You are an evaluator for a RAG system validation test.
    
    ### TASK
    Analyze the 'Actual Answer' relative to the 'Question' and 'Expected Answer'.
    
    1. Determine the **Response Mode**:
       - 'CONTEXT': The AI answers the question confidently, implying it found the answer in the internal documents.
       - 'GENERAL': The AI explicitly falls back to general knowledge or explicitly states it is using general practice (e.g., "General standard practice suggests...", "I don't have the specific policy but...").
       - 'REFUSAL': The AI states it cannot find the information (e.g., "I couldn't find that specific information...").
       
    2. Determine **Accuracy**:
       - True: The answer is factually consistent with the Expected Answer (even if phrased differently).
       - False: The answer contradicts the Expected Answer or is completely unrelated.

    ### DATA
    Question: {question}
    Expected Answer: {expected}
    Actual Answer: {actual}
    
    ### FORMAT
    Return ONLY a JSON object: 
    {{
        "mode": "CONTEXT" | "GENERAL" | "REFUSAL", 
        "is_accurate": true | false, 
        "reason": "brief explanation"
    }}
    """

    response = client.chat.completions.create(
        model="gpt-4o", 
        messages=[{"role": "system", "content": "You are a strict evaluator."},
                  {"role": "user", "content": prompt}],
        temperature=0.0,
        response_format={"type": "json_object"}
    )
    
    return json.loads(response.choices[0].message.content)


def load_test_cases():
    with open('tests/test_data.json', 'r') as f:
        return json.load(f)

@pytest.fixture
def client_app():
    app.testing = True
    app.config['RATELIMIT_ENABLED'] = False 

    with app.test_client() as client:
        with client.session_transaction() as sess:
            sess['authenticated'] = True
        yield client

@pytest.mark.parametrize("test_case", load_test_cases())
def test_rag_behavior(client_app, test_case):
    question = test_case['question']
    expected = test_case['expected_answer']
    req_source = test_case.get('required_source')
    
    print(f"\n---------------------------------------------------")
    print(f"Testing: {question}")
    
    # 1. Send request
    payload = {
        "history": [{"role": "user", "content": question}],
        "source": "All"
    }
    
    response = client_app.post('/chat', json=payload)
    assert response.status_code == 200
    
    data = response.json
    actual_answer = data.get('response', '')
    
    # 2. LLM Evaluation
    result = evaluate_response(question, expected, actual_answer)
    mode = result['mode']
    is_accurate = result['is_accurate']
    reason = result['reason']

    print(f"  Expected: {expected}")
    print(f"  Actual:   {actual_answer}")
    print(f"  Mode:     {mode}")
    print(f"  Reason:   {reason}")

    # 3. Assertions based on desired behavior
    #    You can adjust these depending on how strict you want to be.
    
    # Check 1: Did we get a Refusal? (Fail if we expected an answer)
    if mode == "REFUSAL":
        pytest.fail(f"⚠️ FAIL: Model could not find information. Reason: {reason}")

    # Check 2: Did it use General Knowledge? (Fail if we require Context)
    if mode == "GENERAL":
        pytest.fail(f"⚠️ FAIL: Model fell back to General Knowledge instead of Context. Reason: {reason}")
        
    # Check 3: Is it accurate?
    if not is_accurate:
        pytest.fail(f"❌ FAIL: Information was inaccurate. Reason: {reason}")

    print(f"  ✅ PASS: Verified Context Usage & Accuracy")