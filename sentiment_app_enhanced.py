"""
Sentiment Analyzer - ENHANCED VERSION with Database & Dashboard
Run with: python -m streamlit run sentiment_app_enhanced.py
"""

import streamlit as st
import pandas as pd
import json
import ollama
import re
import sqlite3
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, timedelta
import hashlib

# ============================================
# PAGE CONFIGURATION
# ============================================

st.set_page_config(
    page_title="Sentiment Analyzer Pro",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================
# DATABASE SETUP
# ============================================

def init_database():
    """Initialize SQLite database"""
    conn = sqlite3.connect('sentiment_analysis.db')
    c = conn.cursor()
    
    # Create analyses table
    c.execute('''CREATE TABLE IF NOT EXISTS analyses (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        feedback_hash TEXT UNIQUE,
        feedback_text TEXT,
        sentiment TEXT,
        intent TEXT,
        confidence REAL,
        created_at TIMESTAMP,
        session_id TEXT
    )''')
    
    conn.commit()
    conn.close()

def save_to_database(feedback_text, sentiment, intent, confidence, session_id):
    """Save analysis result to database"""
    conn = sqlite3.connect('sentiment_analysis.db')
    c = conn.cursor()
    
    feedback_hash = hashlib.md5(feedback_text.encode()).hexdigest()
    now = datetime.now()
    
    try:
        c.execute('''INSERT OR REPLACE INTO analyses 
                     (feedback_hash, feedback_text, sentiment, intent, confidence, created_at, session_id)
                     VALUES (?, ?, ?, ?, ?, ?, ?)''',
                  (feedback_hash, feedback_text, sentiment, intent, confidence, now, session_id))
        conn.commit()
    except Exception as e:
        st.error(f"Database error: {e}")
    finally:
        conn.close()

def load_all_analyses(limit=100):
    """Load analyses from database"""
    conn = sqlite3.connect('sentiment_analysis.db')
    query = f"SELECT * FROM analyses ORDER BY created_at DESC LIMIT {limit}"
    df = pd.read_sql_query(query, conn)
    conn.close()
    return df

def get_dashboard_stats():
    """Get statistics for dashboard"""
    conn = sqlite3.connect('sentiment_analysis.db')
    
    # Total count
    total = pd.read_sql_query("SELECT COUNT(*) as count FROM analyses", conn)['count'][0]
    
    # Sentiment distribution
    sentiment_df = pd.read_sql_query("SELECT sentiment, COUNT(*) as count FROM analyses GROUP BY sentiment", conn)
    
    # Intent distribution
    intent_df = pd.read_sql_query("SELECT intent, COUNT(*) as count FROM analyses GROUP BY intent", conn)
    
    # Average confidence
    avg_conf = pd.read_sql_query("SELECT AVG(confidence) as avg FROM analyses", conn)['avg'][0]
    
    # Daily trend (last 7 days)
    daily = pd.read_sql_query("""
        SELECT DATE(created_at) as date, COUNT(*) as count 
        FROM analyses 
        WHERE created_at >= DATE('now', '-7 days')
        GROUP BY DATE(created_at)
        ORDER BY date
    """, conn)
    
    conn.close()
    
    return {
        'total': total,
        'sentiment_df': sentiment_df,
        'intent_df': intent_df,
        'avg_confidence': avg_conf or 0,
        'daily_df': daily
    }

# ============================================
# ANALYSIS FUNCTION
# ============================================

def extract_json_from_response(text):
    """Extract JSON from LLM response"""
    json_match = re.search(r'\{[^{}]*\}', text, re.DOTALL)
    if json_match:
        return json_match.group()
    return text

def parse_sentiment_result(result_text):
    """Parse sentiment result with fallbacks"""
    try:
        result_text = result_text.strip()
        if result_text.startswith('{'):
            data = json.loads(result_text)
        else:
            json_str = extract_json_from_response(result_text)
            data = json.loads(json_str)
        
        return {
            'sentiment': data.get('sentiment', 'unknown'),
            'intent': data.get('intent', 'unknown'),
            'confidence': float(data.get('confidence', 0.5))
        }
    except:
        # Fallback keyword detection
        result_lower = result_text.lower()
        
        # Detect sentiment
        if any(word in result_lower for word in ['positive', 'good', 'great', 'love', 'amazing']):
            sentiment = 'positive'
        elif any(word in result_lower for word in ['negative', 'bad', 'awful', 'terrible', 'hate', 'crashes']):
            sentiment = 'negative'
        else:
            sentiment = 'neutral'
        
        # Detect intent
        if any(word in result_lower for word in ['refund', 'money back', 'charged twice']):
            intent = 'refund_request'
        elif any(word in result_lower for word in ['praise', 'love', 'great']):
            intent = 'praise'
        elif any(word in result_lower for word in ['feature', 'add', 'could you']):
            intent = 'feature_request'
        elif any(word in result_lower for word in ['question', 'how to', 'help']):
            intent = 'support_question'
        elif any(word in result_lower for word in ['crash', 'bug', 'broken']):
            intent = 'complaint'
        else:
            intent = 'unknown'
        
        return {
            'sentiment': sentiment,
            'intent': intent,
            'confidence': 0.7
        }

def analyze_feedback(text, session_id):
    """Analyze feedback and save to database"""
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
        result = parse_sentiment_result(response['response'])
        
        # Save to database
        save_to_database(text, result['sentiment'], result['intent'], result['confidence'], session_id)
        
        return result
    except Exception as e:
        return {
            'sentiment': 'unknown',
            'intent': 'unknown',
            'confidence': 0.0,
            'error': str(e)
        }

# ============================================
# MAIN APP
# ============================================

def main():
    # Initialize database
    init_database()
    
    # Session state for session ID
    if 'session_id' not in st.session_state:
        st.session_state.session_id = hashlib.md5(str(datetime.now()).encode()).hexdigest()
    
    # Sidebar
    with st.sidebar:
        st.image("https://img.icons8.com/color/96/000000/sentiment-analysis.png", width=80)
        st.title("📊 Navigation")
        
        page = st.radio(
            "Choose Page",
            ["🎯 Single Analysis", "📊 Dashboard", "📜 History", "📁 Batch Analysis"]
        )
        
        st.markdown("---")
        st.markdown("### 📈 Stats")
        
        # Show quick stats
        stats = get_dashboard_stats()
        st.metric("Total Analyses", stats['total'])
        st.metric("Avg Confidence", f"{stats['avg_confidence']:.1%}")
    
    # Page: Single Analysis
    if page == "🎯 Single Analysis":
        st.title("🎯 Analyze Customer Feedback")
        st.markdown("Enter customer feedback and get instant sentiment analysis")
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            feedback_text = st.text_area(
                "Customer Feedback:",
                height=150,
                placeholder="e.g., I love this app! It's amazing...",
                key="feedback_input"
            )
        
        with col2:
            st.markdown("### 📝 Examples")
            if st.button("📱 App Crash"):
                feedback_text = "The app crashes every time I try to open it"
            if st.button("⭐ Praise"):
                feedback_text = "Best customer service ever! Very helpful"
            if st.button("💰 Refund"):
                feedback_text = "I was charged twice, please refund"
            if st.button("💡 Feature"):
                feedback_text = "Can you add dark mode please?"
        
        if st.button("🔍 Analyze", type="primary", use_container_width=True):
            if feedback_text:
                with st.spinner("🤔 Analyzing with Llama 3..."):
                    result = analyze_feedback(feedback_text, st.session_state.session_id)
                
                # Display results
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    sentiment_color = {
                        'positive': ('🟢', 'Positive'),
                        'negative': ('🔴', 'Negative'),
                        'neutral': ('🟡', 'Neutral')
                    }.get(result['sentiment'], ('⚪', 'Unknown'))
                    st.metric("Sentiment", f"{sentiment_color[0]} {sentiment_color[1]}")
                
                with col2:
                    intent_icons = {
                        'complaint': ('😤', 'Complaint'),
                        'praise': ('⭐', 'Praise'),
                        'refund_request': ('💰', 'Refund Request'),
                        'feature_request': ('💡', 'Feature Request'),
                        'support_question': ('❓', 'Support Question')
                    }.get(result['intent'], ('📝', result['intent'].title()))
                    st.metric("Intent", f"{intent_icons[0]} {intent_icons[1]}")
                
                with col3:
                    st.metric("Confidence", f"{result['confidence']:.1%}")
                
                st.success("✅ Analysis saved to database!")
            else:
                st.warning("Please enter some feedback")
    
    # Page: Dashboard
    elif page == "📊 Dashboard":
        st.title("📊 Analytics Dashboard")
        st.markdown("Real-time sentiment analytics and trends")
        
        stats = get_dashboard_stats()
        
        # Key metrics row
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Total Analyses", stats['total'], delta=None)
        with col2:
            if len(stats['sentiment_df']) > 0:
                positive_count = stats['sentiment_df'][stats['sentiment_df']['sentiment'] == 'positive']['count'].values
                positive_count = positive_count[0] if len(positive_count) > 0 else 0
                st.metric("Positive Feedback", positive_count)
            else:
                st.metric("Positive Feedback", 0)
        with col3:
            if len(stats['sentiment_df']) > 0:
                negative_count = stats['sentiment_df'][stats['sentiment_df']['sentiment'] == 'negative']['count'].values
                negative_count = negative_count[0] if len(negative_count) > 0 else 0
                st.metric("Negative Feedback", negative_count)
            else:
                st.metric("Negative Feedback", 0)
        with col4:
            st.metric("Avg Confidence", f"{stats['avg_confidence']:.1%}")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Sentiment Distribution")
            if len(stats['sentiment_df']) > 0:
                fig = px.pie(stats['sentiment_df'], values='count', names='sentiment', 
                            title="Sentiment Breakdown",
                            color='sentiment',
                            color_discrete_map={'positive': 'green', 'negative': 'red', 'neutral': 'gray'})
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("No data yet. Start analyzing feedback!")
        
        with col2:
            st.subheader("Intent Distribution")
            if len(stats['intent_df']) > 0:
                fig = px.bar(stats['intent_df'], x='intent', y='count', 
                            title="Intent Breakdown",
                            color='intent')
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("No data yet. Start analyzing feedback!")
        
        # Daily trend
        st.subheader("Daily Analysis Trend")
        if len(stats['daily_df']) > 0:
            fig = px.line(stats['daily_df'], x='date', y='count', 
                         title="Analyses per Day (Last 7 Days)",
                         markers=True)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No trend data available")
    
    # Page: History
    elif page == "📜 History":
        st.title("📜 Analysis History")
        st.markdown("View all past analyses")
        
        # Filters
        col1, col2 = st.columns(2)
        with col1:
            sentiment_filter = st.selectbox("Filter by Sentiment", ["All", "positive", "negative", "neutral"])
        with col2:
            intent_filter = st.selectbox("Filter by Intent", ["All", "complaint", "praise", "refund_request", "feature_request", "support_question"])
        
        # Load data
        df = load_all_analyses(limit=100)
        
        if len(df) > 0:
            # Apply filters
            if sentiment_filter != "All":
                df = df[df['sentiment'] == sentiment_filter]
            if intent_filter != "All":
                df = df[df['intent'] == intent_filter]
            
            # Display
            display_df = df[['created_at', 'feedback_text', 'sentiment', 'intent', 'confidence']].copy()
            display_df['created_at'] = pd.to_datetime(display_df['created_at']).dt.strftime('%Y-%m-%d %H:%M')
            display_df['confidence'] = display_df['confidence'].apply(lambda x: f"{x:.1%}")
            
            st.dataframe(display_df, use_container_width=True)
            
            # Export
            csv = df.to_csv(index=False)
            st.download_button("📥 Export to CSV", csv, "sentiment_history.csv", "text/csv")
        else:
            st.info("No analyses found. Start analyzing feedback!")
    
    # Page: Batch Analysis
    elif page == "📁 Batch Analysis":
        st.title("📁 Batch Analysis")
        st.markdown("Analyze multiple feedbacks at once")
        
        # Sample data
        if st.button("📋 Load Sample Dataset"):
            sample_data = pd.DataFrame({
                'feedback': [
                    "The app crashes constantly",
                    "Love the new update!",
                    "Please add dark mode",
                    "I was charged twice",
                    "How do I reset my password?",
                    "Best purchase ever!",
                    "Customer service is slow",
                    "Can you add export to PDF?"
                ]
            })
            st.session_state.sample_df = sample_data
            st.dataframe(sample_data)
        
        if 'sample_df' in st.session_state:
            if st.button("🚀 Analyze All", type="primary"):
                results = []
                progress = st.progress(0)
                
                for idx, row in st.session_state.sample_df.iterrows():
                    result = analyze_feedback(row['feedback'], st.session_state.session_id)
                    results.append({
                        'feedback': row['feedback'][:100],
                        'sentiment': result['sentiment'],
                        'intent': result['intent'],
                        'confidence': result['confidence']
                    })
                    progress.progress((idx + 1) / len(st.session_state.sample_df))
                
                results_df = pd.DataFrame(results)
                st.success(f"✅ Analyzed {len(results_df)} feedbacks!")
                st.dataframe(results_df)
                
                # Download
                csv = results_df.to_csv(index=False)
                st.download_button("📥 Download Results", csv, "batch_results.csv", "text/csv")
if __name__ == "__main__":
    main()