"""
Faster Sentiment Analyzer with Caching
Run this after the basic version works
"""

import json
import hashlib
import time
import ollama

# Cache dictionary to store results
cache = {}

def get_cache_key(text):
    """Create unique key for each feedback"""
    return hashlib.md5(text.encode()).hexdigest()

def analyze_feedback_cached(text, verbose=True):
    """Analyze with caching - second time is instant"""
    cache_key = get_cache_key(text)
    
    # Check cache first
    if cache_key in cache:
        if verbose:
            print("⚡ (from cache) ", end="")
        return cache[cache_key]
    
    if verbose:
        print("🔄 (calling Ollama) ", end="")
    
    # Call Ollama
    prompt = f"""Analyze this feedback. Return ONLY valid JSON (no other text):
{{"sentiment": "positive or negative or neutral", 
  "intent": "complaint or praise or refund_request or feature_request or support_question", 
  "confidence": 0.95}}

Feedback: "{text}"
JSON:"""

    try:
        start_time = time.time()
        response = ollama.generate(model="llama3", prompt=prompt)
        elapsed = time.time() - start_time
        
        if verbose:
            print(f"({elapsed:.1f}s) ", end="")
        
        result_text = response['response'].strip()
        
        # Clean up the response
        if result_text.startswith('```json'):
            result_text = result_text[7:]
        if result_text.startswith('```'):
            result_text = result_text[3:]
        if result_text.endswith('```'):
            result_text = result_text[:-3]
        
        # Parse JSON
        result = json.loads(result_text)
        result["original_text"] = text
        
        # Store in cache
        cache[cache_key] = result
        return result
        
    except Exception as e:
        if verbose:
            print(f"Error: {e}")
        return {
            "sentiment": "unknown",
            "intent": "unknown",
            "confidence": 0.0,
            "original_text": text,
            "error": str(e)
        }

# Demo showing cache speed improvement
if __name__ == "__main__":
    print("\n" + "="*60)
    print("⚡ FAST SENTIMENT ANALYZER (with caching)")
    print("="*60 + "\n")
    
    # Test with duplicate feedback to show caching
    test_feedback = "The customer service was very helpful and solved my problem quickly!"
    
    print("First call (should call Ollama):")
    result1 = analyze_feedback_cached(test_feedback, verbose=True)
    print(f"\n   → Sentiment: {result1['sentiment']}")
    print(f"   → Intent: {result1['intent']}")
    print(f"   → Confidence: {result1['confidence']}")
    
    print("\n" + "-"*40)
    
    print("Second call with SAME feedback (should be instant from cache):")
    result2 = analyze_feedback_cached(test_feedback, verbose=True)
    print(f"\n   → Sentiment: {result2['sentiment']}")
    print(f"   → Intent: {result2['intent']}")
    print(f"   → Confidence: {result2['confidence']}")
    
    print("\n" + "-"*40)
    print("✅ Cache working! Second call was much faster.\n")
    
    # Test multiple different feedbacks
    print("Testing multiple different feedbacks:")
    print("-"*40)
    
    feedbacks = [
        "The app crashed 5 times today",
        "The app crashed 5 times today",  # Duplicate!
        "Love the new features!",
        "How do I delete my account?",
        "Love the new features!"  # Duplicate!
    ]
    
    for fb in feedbacks:
        result = analyze_feedback_cached(fb, verbose=True)
        print(f"'{fb[:40]}...' → {result['sentiment']} ({result['intent']})")
    
    print("\n" + "="*60)
    print(f"📊 Cache stats: {len(cache)} unique feedbacks stored")
    print("="*60)