"""
Sentiment & Intent Analyzer - Working version for your Windows setup
"""

import json
import sys

# Try to import ollama
try:
    import ollama
    OLLAMA_AVAILABLE = True
    print("✅ Ollama found!")
except ImportError:
    print("❌ Installing ollama package...")
    import subprocess
    subprocess.check_call([sys.executable, "-m", "pip", "install", "ollama"])
    import ollama
    OLLAMA_AVAILABLE = True
    print("✅ Ollama installed successfully!")

def analyze_feedback(text):
    """
    Analyze customer feedback using Ollama with Llama 3
    """
    
    # The prompt - carefully designed for JSON output
    prompt = f"""Analyze this customer feedback and respond with ONLY valid JSON (no other text, no markdown):

Feedback: "{text}"

Return exactly this structure:
{{"sentiment": "positive or negative or neutral", "intent": "complaint or praise or refund_request or feature_request or support_question", "confidence": 0.95}}

Examples:
"Love this app!" -> {{"sentiment": "positive", "intent": "praise", "confidence": 0.95}}
"The app crashes" -> {{"sentiment": "negative", "intent": "complaint", "confidence": 0.90}}
"""

    try:
        # Call Ollama
        response = ollama.generate(model="llama3", prompt=prompt)
        result_text = response['response'].strip()
        
        # Clean up the response (remove markdown if present)
        if result_text.startswith('```json'):
            result_text = result_text[7:]
        if result_text.startswith('```'):
            result_text = result_text[3:]
        if result_text.endswith('```'):
            result_text = result_text[:-3]
        
        # Parse JSON
        result = json.loads(result_text)
        result["original_text"] = text
        return result
        
    except Exception as e:
        print(f"Error: {e}")
        return {
            "sentiment": "unknown",
            "intent": "unknown", 
            "confidence": 0.0,
            "original_text": text,
            "error": str(e)
        }

# Test the function
if __name__ == "__main__":
    print("\n" + "="*60)
    print("🎯 SENTIMENT & INTENT ANALYZER")
    print("="*60 + "\n")
    
    # Test cases
    test_feedbacks = [
        "The app is absolutely amazing! Best purchase ever.",
        "I've been waiting for support for 3 days. This is unacceptable.",
        "Can you add dark mode to the app?",
        "My credit card was charged twice. I need a refund.",
        "How do I reset my password?"
    ]
    
    for feedback in test_feedbacks:
        print(f"📝 Input: {feedback}")
        result = analyze_feedback(feedback)
        print(f"   → Sentiment: {result['sentiment']}")
        print(f"   → Intent: {result['intent']}")
        print(f"   → Confidence: {result['confidence']}")
        print("-" * 40)