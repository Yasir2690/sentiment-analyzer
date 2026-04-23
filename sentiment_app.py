"""
Sentiment & Intent Analyzer - Web Interface
Run with: streamlit run sentiment_app.py
"""

import streamlit as st
import pandas as pd
import json
import ollama
from datetime import datetime
import plotly.express as px

# Page configuration
st.set_page_config(
    page_title="Sentiment Analyzer",
    page_icon="🎯",
    layout="wide"
)

# Title
st.title("🎯 Customer Feedback Intelligence Platform")
st.markdown("*AI-powered sentiment and intent analysis using Llama 3*")

# Sidebar
with st.sidebar:
    st.header("⚙️ About")
    st.markdown("""
    This tool analyzes customer feedback and identifies:
    - **Sentiment**: Positive, Negative, or Neutral
    - **Intent**: Complaint, Praise, Refund Request, Feature Request, or Support Question
    - **Confidence**: How confident the model is
    
    ### How to use:
    1. Enter feedback in the text box
    2. Click "Analyze"
    3. Get instant results!
    
    ### Example feedback:
    - "The app crashes constantly" → Negative + Complaint
    - "Love the new update!" → Positive + Praise
    - "Can you add dark mode?" → Neutral + Feature Request
    """)

# Function to analyze feedback
def analyze_feedback(text):
    """Call Ollama to analyze sentiment and intent"""
    prompt = f"""Analyze this feedback. Return ONLY valid JSON:
{{"sentiment": "positive or negative or neutral", 
  "intent": "complaint or praise or refund_request or feature_request or support_question", 
  "confidence": 0.95}}

Feedback: "{text}"
JSON:"""
    
    try:
        response = ollama.generate(model="llama3", prompt=prompt)
        result_text = response['response'].strip()
        
        # Clean up
        if result_text.startswith('```json'):
            result_text = result_text[7:]
        if result_text.startswith('```'):
            result_text = result_text[3:]
        if result_text.endswith('```'):
            result_text = result_text[:-3]
        
        result = json.loads(result_text)
        return result
    except Exception as e:
        return {
            "sentiment": "error",
            "intent": "error",
            "confidence": 0,
            "error": str(e)
        }

# Main content - two tabs
tab1, tab2 = st.tabs(["📝 Single Analysis", "📊 Batch Analysis"])

# Tab 1: Single Analysis
with tab1:
    st.header("Analyze Single Feedback")
    
    # Text input
    feedback_text = st.text_area(
        "Enter customer feedback:",
        height=150,
        placeholder="e.g., The app is amazing but the checkout button is broken...",
        key="single_input"
    )
    
    col1, col2, col3 = st.columns([1, 1, 3])
    with col1:
        analyze_button = st.button("🔍 Analyze", type="primary", use_container_width=True)
    
    if analyze_button and feedback_text:
        with st.spinner("Analyzing with Llama 3..."):
            result = analyze_feedback(feedback_text)
        
        # Display results in columns
        col1, col2, col3 = st.columns(3)
        
        with col1:
            sentiment_color = {
                "positive": "🟢 Positive",
                "negative": "🔴 Negative",
                "neutral": "🟡 Neutral"
            }.get(result.get('sentiment', 'unknown'), "⚪ Unknown")
            st.metric("Sentiment", sentiment_color)
        
        with col2:
            intent_icons = {
                "praise": "⭐ Praise",
                "complaint": "😤 Complaint",
                "refund_request": "💰 Refund Request",
                "feature_request": "💡 Feature Request",
                "support_question": "❓ Support Question"
            }
            intent_display = intent_icons.get(result.get('intent', 'unknown'), result.get('intent', 'Unknown'))
            st.metric("Intent", intent_display)
        
        with col3:
            confidence = result.get('confidence', 0)
            st.metric("Confidence", f"{confidence:.1%}")
        
        # Show original text
        st.markdown("---")
        st.markdown("**📝 Original Feedback:**")
        st.info(feedback_text)
        
        # Show full JSON response
        with st.expander("View JSON Response"):
            st.json(result)
    
    elif analyze_button and not feedback_text:
        st.warning("Please enter some feedback to analyze")

# Tab 2: Batch Analysis
with tab2:
    st.header("Batch Process Multiple Feedbacks")
    
    # File upload or examples
    option = st.radio(
        "Choose input method:",
        ["Use sample data", "Upload CSV file"]
    )
    
    if option == "Use sample data":
        if st.button("Load Sample Feedback Data"):
            sample_data = pd.DataFrame({
                'feedback': [
                    "The checkout process is broken on mobile",
                    "Love the new update! The UI is much cleaner",
                    "Please add two-factor authentication",
                    "I was charged twice but never got confirmation",
                    "Your documentation is excellent",
                    "The app crashes when uploading large files",
                    "Can you help me export my data?",
                    "Best customer service ever!"
                ]
            })
            st.dataframe(sample_data)
            
            if st.button("🚀 Analyze All Samples"):
                results = []
                progress_bar = st.progress(0)
                status_text = st.empty()
                
                for idx, row in sample_data.iterrows():
                    status_text.text(f"Analyzing {idx+1}/{len(sample_data)}...")
                    result = analyze_feedback(row['feedback'])
                    results.append({
                        'feedback': row['feedback'],
                        'sentiment': result.get('sentiment', 'error'),
                        'intent': result.get('intent', 'error'),
                        'confidence': result.get('confidence', 0)
                    })
                    progress_bar.progress((idx + 1) / len(sample_data))
                
                status_text.text("✅ Analysis complete!")
                results_df = pd.DataFrame(results)
                
                # Display results
                st.success(f"Analyzed {len(results_df)} feedbacks!")
                st.dataframe(results_df)
                
                # Download button
                csv = results_df.to_csv(index=False)
                st.download_button(
                    label="📥 Download Results CSV",
                    data=csv,
                    file_name=f"sentiment_analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                    mime="text/csv"
                )
                
                # Simple chart
                st.subheader("Sentiment Distribution")
                sentiment_counts = results_df['sentiment'].value_counts()
                fig = px.pie(values=sentiment_counts.values, names=sentiment_counts.index, title="Sentiment Breakdown")
                st.plotly_chart(fig, use_container_width=True)
    
    else:
        st.info("Upload a CSV file with a 'feedback' column")
        uploaded_file = st.file_uploader("Choose CSV file", type="csv")
        
        if uploaded_file:
            df = pd.read_csv(uploaded_file)
            st.write("Preview:")
            st.dataframe(df.head())
            
            if 'feedback' in df.columns:
                if st.button("🚀 Analyze Uploaded File"):
                    # Similar batch processing as above
                    st.warning("Batch processing for uploaded files - implement similar to sample data")
            else:
                st.error("CSV must have a 'feedback' column")

# Footer
st.markdown("---")
st.markdown("💡 **Powered by Llama 3 (Ollama) | Built with Streamlit**")