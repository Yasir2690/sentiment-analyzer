"""
Sentiment Analyzer - FIXED VERSION (Better JSON handling)
Run with: python -m streamlit run sentiment_app_fixed.py
"""

import streamlit as st
import pandas as pd
import json
import ollama
import re
from datetime import datetime

st.set_page_config(page_title="Sentiment Analyzer", page_icon="🎯", layout="wide")

st.title("🎯 Customer Feedback Intelligence Platform")
st.markdown("*AI-powered sentiment and intent analysis using Llama 3*")

with st.sidebar:
    st.header("⚙️ About")
    st.markdown("""
    Analyzes customer feedback for:
    - **Sentiment**: Positive, Negative, Neutral
    - **Intent**: Complaint, Praise, Refund Request, Feature Request, Support Question
    - **Confidence**: 0-100%
    """)

def extract_json_from_response(text):
    """Extract JSON from LLM response (handles messy output)"""
    # Try to find JSON between curly braces
    json_match = re.search(r'\{[^{}]*\}', text, re.DOTALL)
    if json_match:
        return json_match.group()
    
    # Try to find anything that looks like key-value pairs
    lines = text.strip().split('\n')
    for line in lines:
        if '{' in line and '}' in line:
            start = line.find('{')
            end = line.rfind('}') + 1
            return line[start:end]
    
    return text

def parse_sentiment_result(result_text):
    """Parse sentiment result with fallbacks"""
    try:
        # Clean the result text
        result_text = result_text.strip()
        
        # Try direct JSON parsing
        if result_text.startswith('{'):
            data = json.loads(result_text)
        else:
            # Try to extract JSON
            json_str = extract_json_from_response(result_text)
            data = json.loads(json_str)
        
        return {
            'sentiment': data.get('sentiment', 'unknown'),
            'intent': data.get('intent', 'unknown'),
            'confidence': float(data.get('confidence', 0.5))
        }
    except:
        # Fallback: try to extract from text
        result_lower = result_text.lower()
        
        # Detect sentiment
        if any(word in result_lower for word in ['positive', 'good', 'great', 'love', 'amazing']):
            sentiment = 'positive'
        elif any(word in result_lower for word in ['negative', 'bad', 'awful', 'terrible', 'hate', 'crashes']):
            sentiment = 'negative'
        else:
            sentiment = 'neutral'
        
        # Detect intent
        if any(word in result_lower for word in ['refund', 'money back', 'charged twice', 'double charge']):
            intent = 'refund_request'
        elif any(word in result_lower for word in ['praise', 'love', 'great', 'amazing', 'best']):
            intent = 'praise'
        elif any(word in result_lower for word in ['feature', 'add', 'could you', 'would be great']):
            intent = 'feature_request'
        elif any(word in result_lower for word in ['question', 'how to', 'help', 'support']):
            intent = 'support_question'
        elif any(word in result_lower for word in ['crash', 'bug', 'broken', 'issue', 'problem']):
            intent = 'complaint'
        else:
            intent = 'unknown'
        
        return {
            'sentiment': sentiment,
            'intent': intent,
            'confidence': 0.7  # Default confidence for fallback
        }

def analyze_feedback(text):
    """Analyze feedback with robust parsing"""
    
    # Simplified prompt for more reliable output
    prompt = f"""Analyze this customer feedback. Return ONLY a JSON object with these exact keys: sentiment, intent, confidence.

Feedback: "{text}"

Possible sentiment values: positive, negative, neutral
Possible intent values: complaint, praise, refund_request, feature_request, support_question
Confidence should be a number between 0 and 1.

Example response format:
{{"sentiment": "negative", "intent": "complaint", "confidence": 0.95}}

Now respond with ONLY the JSON object, no other text:"""
    
    try:
        response = ollama.generate(model="llama3", prompt=prompt)
        result_text = response['response'].strip()
        
        # Parse with fallback
        result = parse_sentiment_result(result_text)
        result['original_text'] = text
        return result
        
    except Exception as e:
        st.error(f"Error: {str(e)}")
        return {
            'sentiment': 'unknown',
            'intent': 'unknown',
            'confidence': 0.0,
            'original_text': text,
            'error': str(e)
        }

# ============================================
# WEB INTERFACE
# ============================================

tab1, tab2 = st.tabs(["📝 Single Analysis", "📊 Batch Analysis"])

# Tab 1: Single Analysis
with tab1:
    st.header("Analyze Single Feedback")
    
    feedback_text = st.text_area(
        "Enter customer feedback:",
        height=120,
        placeholder="e.g., The app crashes when I try to checkout...",
        key="single_input"
    )
    
    col1, col2 = st.columns([1, 5])
    with col1:
        analyze_button = st.button("🔍 Analyze", type="primary", use_container_width=True)
    
    if analyze_button and feedback_text:
        with st.spinner("🤔 Analyzing with Llama 3..."):
            result = analyze_feedback(feedback_text)
        
        # Display results in nice cards
        col1, col2, col3 = st.columns(3)
        
        with col1:
            # Sentiment with color
            sentiment = result.get('sentiment', 'unknown')
            sentiment_display = {
                'positive': ('🟢', 'Positive'),
                'negative': ('🔴', 'Negative'),
                'neutral': ('🟡', 'Neutral'),
                'unknown': ('⚪', 'Unknown')
            }.get(sentiment, ('⚪', 'Unknown'))
            st.metric("Sentiment", f"{sentiment_display[0]} {sentiment_display[1]}")
        
        with col2:
            # Intent with icon
            intent = result.get('intent', 'unknown')
            intent_display = {
                'complaint': ('😤', 'Complaint'),
                'praise': ('⭐', 'Praise'),
                'refund_request': ('💰', 'Refund Request'),
                'feature_request': ('💡', 'Feature Request'),
                'support_question': ('❓', 'Support Question'),
                'unknown': ('📝', 'Unknown')
            }.get(intent, ('📝', intent.title() if intent != 'unknown' else 'Unknown'))
            st.metric("Intent", f"{intent_display[0]} {intent_display[1]}")
        
        with col3:
            confidence = result.get('confidence', 0)
            st.metric("Confidence", f"{confidence:.1%}")
        
        # Show original text
        st.markdown("---")
        st.markdown("**📝 Original Feedback:**")
        st.info(feedback_text)
        
        # Show raw response for debugging (expandable)
        if 'error' in result:
            with st.expander("⚠️ Debug Info"):
                st.write("Error:", result.get('error'))
    
    elif analyze_button and not feedback_text:
        st.warning("⚠️ Please enter some feedback to analyze")

# Tab 2: Batch Analysis
with tab2:
    st.header("Batch Process Multiple Feedbacks")
    
    # Sample data
    if st.button("📋 Load Sample Data"):
        sample_data = pd.DataFrame({
            'feedback': [
                "I was charged twice for my subscription. Please refund the duplicate charge.",
                "Love the new update! The interface is much cleaner now.",
                "The app crashes every time I try to upload a photo.",
                "Can you please add dark mode?",
                "How do I reset my password? The help page is confusing."
            ]
        })
        st.dataframe(sample_data)
        
        if st.button("🚀 Analyze Batch"):
            results = []
            progress = st.progress(0)
            
            for idx, row in sample_data.iterrows():
                result = analyze_feedback(row['feedback'])
                results.append({
                    'feedback': row['feedback'][:100] + ('...' if len(row['feedback']) > 100 else ''),
                    'sentiment': result.get('sentiment', 'error'),
                    'intent': result.get('intent', 'error'),
                    'confidence': result.get('confidence', 0)
                })
                progress.progress((idx + 1) / len(sample_data))
            
            results_df = pd.DataFrame(results)
            st.success(f"✅ Analyzed {len(results_df)} feedbacks!")
            st.dataframe(results_df)
            
            # Download
            csv = results_df.to_csv(index=False)
            st.download_button("📥 Download CSV", csv, "analysis_results.csv", "text/csv")

st.markdown("---")
st.markdown("💡 **Powered by Llama 3 via Ollama** | Built with Streamlit")