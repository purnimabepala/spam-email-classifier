import os
import pickle
import json
import pandas as pd
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
from wordcloud import WordCloud

# Import preprocessing
from preprocess import clean_text

# Page Configuration
st.set_page_config(
    page_title="Spam Classifier Dashboard",
    page_icon="🔮",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Premium CSS Injection
st.markdown("""
<style>
    /* Dark Premium Styling */
    .stApp {
        background-color: #0E1117;
        color: #ECECF1;
    }
    
    /* Title Gradient */
    .title-gradient {
        background: linear-gradient(135deg, #a78bfa 0%, #8b5cf6 50%, #6366f1 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 800;
        font-size: 2.8rem;
        margin-bottom: 5px;
    }
    
    .subtitle-text {
        color: #9CA3AF;
        font-size: 1.1rem;
        margin-bottom: 25px;
    }
    
    /* Glassmorphic card styling */
    .glass-card {
        background: rgba(255, 255, 255, 0.03);
        border-radius: 16px;
        padding: 24px;
        border: 1px solid rgba(255, 255, 255, 0.08);
        backdrop-filter: blur(8px);
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.3);
        margin-bottom: 20px;
    }
    
    /* Result Cards */
    .spam-card {
        background: rgba(239, 68, 68, 0.05);
        border: 1px solid rgba(239, 68, 68, 0.25);
        border-radius: 16px;
        padding: 24px;
        box-shadow: 0 8px 32px 0 rgba(239, 68, 68, 0.1);
        margin-bottom: 20px;
    }
    
    .ham-card {
        background: rgba(16, 185, 129, 0.05);
        border: 1px solid rgba(16, 185, 129, 0.25);
        border-radius: 16px;
        padding: 24px;
        box-shadow: 0 8px 32px 0 rgba(16, 185, 129, 0.1);
        margin-bottom: 20px;
    }
    
    .result-title {
        font-size: 1.8rem;
        font-weight: 700;
        margin-bottom: 10px;
        display: flex;
        align-items: center;
    }
    
    /* Sidebar styling tweaks */
    section[data-testid="stSidebar"] {
        background-color: #0B0D13;
        border-right: 1px solid rgba(255, 255, 255, 0.05);
    }
    
    /* Buttons */
    div.stButton > button {
        background: linear-gradient(135deg, #8b5cf6 0%, #6366f1 100%);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 10px 24px;
        font-weight: 600;
        transition: all 0.3s ease;
    }
    div.stButton > button:hover {
        background: linear-gradient(135deg, #a78bfa 0%, #8b5cf6 100%);
        transform: translateY(-2px);
        box-shadow: 0 4px 15px rgba(139, 92, 246, 0.4);
    }
    
    /* Stepper view */
    .step-box {
        background: rgba(255, 255, 255, 0.02);
        border-left: 3px solid #8b5cf6;
        padding: 12px;
        margin-bottom: 10px;
        border-radius: 0 8px 8px 0;
    }
    
    .step-label {
        font-size: 0.85rem;
        color: #9CA3AF;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    .step-content {
        font-size: 1.05rem;
        font-family: monospace;
        color: #ECECF1;
    }
</style>
""", unsafe_allow_html=True)

# Helper function to plot comparison
def plot_comparison(metrics):
    models = list(metrics.keys())
    accuracies = [metrics[m]["accuracy"] for m in models]
    precisions = [metrics[m]["precision"] for m in models]
    
    x = np.arange(len(models))
    width = 0.35
    
    fig, ax = plt.subplots(figsize=(10, 5))
    fig.patch.set_facecolor('#0E1117')
    ax.set_facecolor('#0E1117')
    
    rects1 = ax.bar(x - width/2, accuracies, width, label='Accuracy', color='#8b5cf6')
    rects2 = ax.bar(x + width/2, precisions, width, label='Precision', color='#10b981')
    
    ax.set_ylabel('Scores', color='#ECECF1')
    ax.set_title('Model Performance Comparison', color='#ECECF1', fontsize=14, pad=15)
    ax.set_xticks(x)
    ax.set_xticklabels(models, color='#ECECF1')
    ax.tick_params(axis='y', colors='#ECECF1')
    ax.legend(facecolor='#0E1117', edgecolor=(1.0, 1.0, 1.0, 0.15), labelcolor='#ECECF1')
    
    # Hide top and right spines
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_color((1.0, 1.0, 1.0, 0.15))
    ax.spines['bottom'].set_color((1.0, 1.0, 1.0, 0.15))
    
    # Add values on top of bars
    def autolabel(rects):
        for rect in rects:
            height = rect.get_height()
            ax.annotate(f'{height:.2f}',
                        xy=(rect.get_x() + rect.get_width() / 2, height),
                        xytext=(0, 3),  # 3 points vertical offset
                        textcoords="offset points",
                        ha='center', va='bottom', color='#ECECF1', fontsize=9)
            
    autolabel(rects1)
    autolabel(rects2)
    
    return fig

# Helper function to plot confusion matrix
def plot_confusion_matrix(cm, model_name="Naive Bayes"):
    fig, ax = plt.subplots(figsize=(5, 4))
    fig.patch.set_facecolor('#0E1117')
    ax.set_facecolor('#0E1117')
    
    # Draw simple heatmap
    cax = ax.matshow(cm, cmap='Purples', alpha=0.8)
    
    # Labels
    ax.set_xticklabels([''] + ['Ham', 'Spam'], color='#ECECF1')
    ax.set_yticklabels([''] + ['Ham', 'Spam'], color='#ECECF1')
    
    # Grid elements
    for i in range(2):
        for j in range(2):
            val = cm[i][j]
            ax.text(j, i, f"{val}", va='center', ha='center', fontsize=16, 
                    color="white" if val > sum(sum(row) for row in cm)/3 else "#ECECF1",
                    weight='bold')
            
    plt.xlabel('Predicted Label', color='#ECECF1')
    plt.ylabel('True Label', color='#ECECF1')
    ax.tick_params(axis='x', colors='#ECECF1')
    ax.tick_params(axis='y', colors='#ECECF1')
    ax.spines['top'].set_color((1.0, 1.0, 1.0, 0.15))
    ax.spines['bottom'].set_color((1.0, 1.0, 1.0, 0.15))
    ax.spines['left'].set_color((1.0, 1.0, 1.0, 0.15))
    ax.spines['right'].set_color((1.0, 1.0, 1.0, 0.15))
    plt.title(f'{model_name} Confusion Matrix', color='#ECECF1', pad=20, fontsize=12)
    return fig

# Word cloud generator
def make_wordcloud(text, title, colormap):
    wc = WordCloud(
        width=600, 
        height=300, 
        background_color='#0E1117', 
        colormap=colormap, 
        max_words=80
    ).generate(text)
    
    fig, ax = plt.subplots(figsize=(6, 3))
    fig.patch.set_facecolor('#0E1117')
    ax.set_facecolor('#0E1117')
    ax.imshow(wc, interpolation='bilinear')
    ax.axis('off')
    return fig

# Main Navigation
st.markdown("<div class='title-gradient'>Spam Email Classifier</div>", unsafe_allow_html=True)
st.markdown("<div class='subtitle-text'>A state-of-the-art NLP platform to detect and analyze spam messages.</div>", unsafe_allow_html=True)

# Check if model exists
model_exists = os.path.exists("model/model.pkl") and os.path.exists("model/vectorizer.pkl")

# Sidebar
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/561/561127.png", width=70)
    st.markdown("### System Configuration")
    
    if model_exists:
        st.success("✅ Models Trained & Loaded")
        
        # Load details
        with open("model/comparison_metrics.json", "r") as f:
            metrics = json.load(f)
        nb_accuracy = metrics["Multinomial Naive Bayes"]["accuracy"]
        nb_precision = metrics["Multinomial Naive Bayes"]["precision"]
        
        st.metric("Primary Accuracy", f"{nb_accuracy*100:.2f}%")
        st.metric("Primary Precision", f"{nb_precision*100:.2f}%")
        
        # Trigger retraining
        st.markdown("---")
        st.markdown("Need to retrain the models with the latest dataset?")
        if st.button("Retrain Pipeline"):
            with st.spinner("Executing train_model.py..."):
                try:
                    import train_model
                    train_model.main()
                    st.success("Pipeline executed successfully!")
                    st.rerun()
                except Exception as e:
                    st.error(f"Error training: {e}")
    else:
        st.warning("⚠️ Models not trained yet!")
        st.markdown("The vectorizer and prediction models are missing. Click below to download the dataset and train the ML classifiers.")
        if st.button("Run Training Pipeline"):
            with st.spinner("Downloading dataset & training models..."):
                try:
                    import train_model
                    train_model.main()
                    st.success("Training complete!")
                    st.rerun()
                except Exception as e:
                    st.error(f"Error running training pipeline: {e}")

if model_exists:
    # Load model and vectorizer
    with open("model/model.pkl", "rb") as f:
        model = pickle.load(f)
    with open("model/vectorizer.pkl", "rb") as f:
        tfidf = pickle.load(f)
        
    # Tab Layout
    tab1, tab2, tab3 = st.tabs(["🔮 Interactive Classifier", "📊 Visual Analytics", "⚙️ Model Performance"])
    
    # ---------------- TAB 1: CLASSIFIER ----------------
    with tab1:
        col1, col2 = st.columns([2, 1])
        
        with col1:
            st.markdown("### Test Your Message")
            st.markdown("Enter an email or SMS message to run it through the Naive Bayes NLP pipeline.")
            
            # Message input template management
            if 'msg_input' not in st.session_state:
                st.session_state.msg_input = ""
                
            # Quickfill template buttons
            st.write("💡 **Quick Templates:** Click a sample below to autofill the field:")
            t_col1, t_col2, t_col3 = st.columns(3)
            with t_col1:
                if st.button("📝 Standard Ham (Friend)", use_container_width=True):
                    st.session_state.msg_input = "Hey, are you still planning on going to the gym tonight? Let me know, I can drive."
            with t_col2:
                if st.button("🚨 Classic Spam (iPhone Prize)", use_container_width=True):
                    st.session_state.msg_input = "URGENT! You have won a 1-year free membership + a brand new iPhone 15! Claim here: http://get-your-prize.com"
            with t_col3:
                if st.button("💼 Office Ham (Meeting)", use_container_width=True):
                    st.session_state.msg_input = "Hi team, please find the deck for tomorrow morning's project presentation attached. Let me know if you have feedback."
            
            # Interactive Textbox
            user_input = st.text_area(
                "Enter Email/SMS Message:", 
                value=st.session_state.msg_input, 
                placeholder="Type here...", 
                height=150,
                key="input_area"
            )
            
            # Sync session state
            if user_input != st.session_state.msg_input:
                st.session_state.msg_input = user_input
                
            predict_btn = st.button("Predict Classification")
            
            if predict_btn and user_input.strip() != "":
                # Run Preprocessing
                cleaned = clean_text(user_input)
                
                if cleaned == "":
                    st.error("Error: The message is too short or contains only stopwords. Please write a longer message.")
                else:
                    # Transform
                    vectorized = tfidf.transform([cleaned]).toarray()
                    
                    # Predict
                    prediction = model.predict(vectorized)[0]
                    prob = model.predict_proba(vectorized)[0] # [P(ham), P(spam)]
                    spam_confidence = prob[1]
                    
                    # Result Display
                    if prediction == 1:
                        st.markdown(f"""
                        <div class="spam-card">
                            <div class="result-title">❌ Spam Message Detected</div>
                            <p>This message has been flagged as potential spam. Avoid clicking links or replying to this sender.</p>
                            <h3>Spam Probability: {spam_confidence*100:.1f}%</h3>
                        </div>
                        """, unsafe_allow_html=True)
                    else:
                        st.markdown(f"""
                        <div class="ham-card">
                            <div class="result-title">✅ Safe Message (Not Spam)</div>
                            <p>This message appears to be safe and legitimate (Ham).</p>
                            <h3>Spam Probability: {spam_confidence*100:.1f}%</h3>
                        </div>
                        """, unsafe_allow_html=True)
                    
                    # Show progress bar
                    st.write("Spam Risk Score Indicator:")
                    st.progress(float(spam_confidence))
            elif predict_btn:
                st.warning("Please type a message first or click one of the quick templates.")
                
        with col2:
            st.markdown("### NLP Pipeline View")
            st.markdown("This panel demonstrates how the machine learning model parses your text. Write or select a template, and hit **Predict** to see the pipeline visualization.")
            
            if st.session_state.msg_input.strip() != "":
                raw_text = st.session_state.msg_input
                
                # Show pipeline
                st.markdown("<div class='step-box'><div class='step-label'>1. Raw Input</div><div class='step-content'>\"" + raw_text[:120] + ("..." if len(raw_text) > 120 else "") + "\"</div></div>", unsafe_allow_html=True)
                st.markdown("<div class='step-box'><div class='step-label'>2. Lowercase</div><div class='step-content'>\"" + raw_text.lower()[:120] + ("..." if len(raw_text) > 120 else "") + "\"</div></div>", unsafe_allow_html=True)
                
                # NLTK cleaning intermediate steps
                from nltk.tokenize import word_tokenize
                try:
                    toks = word_tokenize(raw_text.lower())
                except Exception:
                    toks = raw_text.lower().split()
                st.markdown("<div class='step-box'><div class='step-label'>3. Tokenized</div><div class='step-content'>" + str(toks[:8]) + ("..." if len(toks) > 8 else "") + "</div></div>", unsafe_allow_html=True)
                
                cleaned_val = clean_text(raw_text)
                st.markdown("<div class='step-box'><div class='step-label'>4. Stopwords & Punctuation Removed</div><div class='step-content'>\"" + cleaned_val[:120] + ("..." if len(cleaned_val) > 120 else "") + "\"</div></div>", unsafe_allow_html=True)
                st.markdown("<div class='step-box'><div class='step-label'>5. Porter Stemming (Root Words)</div><div class='step-content'>\"" + cleaned_val[:120] + ("..." if len(cleaned_val) > 120 else "") + "\"</div></div>", unsafe_allow_html=True)
            else:
                st.info("Select a template or input text to view the step-by-step tokenization process here.")
                
    # ---------------- TAB 2: INSIGHTS & ANALYTICS ----------------
    with tab2:
        st.markdown("### Dataset Visual Insights")
        
        # Load cleaned csv for analytics
        if os.path.exists("dataset/cleaned_spam.csv"):
            df = pd.read_csv("dataset/cleaned_spam.csv")
            
            # Row stats
            tot_messages = len(df)
            spam_count = len(df[df['label'] == 1])
            ham_count = len(df[df['label'] == 0])
            
            col_stat1, col_stat2, col_stat3 = st.columns(3)
            with col_stat1:
                st.metric("Total Unique Messages", f"{tot_messages:,}")
            with col_stat2:
                st.metric("Legitimate Messages (Ham)", f"{ham_count:,}", f"{(ham_count/tot_messages)*100:.1f}%")
            with col_stat3:
                st.metric("Spam Messages", f"{spam_count:,}", f"-{(spam_count/tot_messages)*100:.1f}%", delta_color="inverse")
            
            st.markdown("---")
            
            # Word Clouds
            st.markdown("#### Top Keyword Word Clouds")
            st.write("These word clouds show the most frequent stems found in Spam vs. Ham messages in the training set.")
            
            wc_col1, wc_col2 = st.columns(2)
            
            # Combined text strings
            spam_text = " ".join(df[df['label'] == 1]['cleaned_message'].dropna().astype(str))
            ham_text = " ".join(df[df['label'] == 0]['cleaned_message'].dropna().astype(str))
            
            with wc_col1:
                st.markdown("<h5 style='text-align: center; color: #ef4444;'>🚫 Common Spam Stems</h5>", unsafe_allow_html=True)
                if spam_text.strip():
                    fig_sc = make_wordcloud(spam_text, "Spam Keywords", "Reds")
                    st.pyplot(fig_sc)
                else:
                    st.write("No data available.")
            with wc_col2:
                st.markdown("<h5 style='text-align: center; color: #10b981;'>💚 Common Ham Stems</h5>", unsafe_allow_html=True)
                if ham_text.strip():
                    fig_hc = make_wordcloud(ham_text, "Ham Keywords", "Greens")
                    st.pyplot(fig_hc)
                else:
                    st.write("No data available.")
                    
            st.markdown("---")
            
            # Length Distributions
            st.markdown("#### Message Length Distribution Analysis")
            st.write("Spam messages generally tend to be significantly longer than normal ham messages because they contain detailed pitches, disclaimers, and contact details.")
            
            # Add length columns if not present
            df['char_count'] = df['message'].astype(str).apply(len)
            df['word_count'] = df['message'].astype(str).apply(lambda x: len(x.split()))
            
            len_col1, len_col2 = st.columns(2)
            
            with len_col1:
                st.markdown("<h5 style='text-align: center; color: #a78bfa;'>Character Count Comparison</h5>", unsafe_allow_html=True)
                fig_char, ax_char = plt.subplots(figsize=(6, 3.5))
                fig_char.patch.set_facecolor('#0E1117')
                ax_char.set_facecolor('#0E1117')
                
                # Plot histograms
                ax_char.hist(df[df['label'] == 0]['char_count'], bins=40, range=(0, 250), alpha=0.6, label='Ham', color='#10b981', density=True)
                ax_char.hist(df[df['label'] == 1]['char_count'], bins=40, range=(0, 250), alpha=0.6, label='Spam', color='#ef4444', density=True)
                
                ax_char.set_xlabel('Character Count', color='#ECECF1')
                ax_char.tick_params(colors='#ECECF1')
                ax_char.legend(facecolor='#0E1117', edgecolor=(1.0, 1.0, 1.0, 0.15), labelcolor='#ECECF1')
                ax_char.spines['top'].set_visible(False)
                ax_char.spines['right'].set_visible(False)
                ax_char.spines['left'].set_color((1.0, 1.0, 1.0, 0.15))
                ax_char.spines['bottom'].set_color((1.0, 1.0, 1.0, 0.15))
                st.pyplot(fig_char)
                
            with len_col2:
                st.markdown("<h5 style='text-align: center; color: #a78bfa;'>Word Count Comparison</h5>", unsafe_allow_html=True)
                fig_word, ax_word = plt.subplots(figsize=(6, 3.5))
                fig_word.patch.set_facecolor('#0E1117')
                ax_word.set_facecolor('#0E1117')
                
                ax_word.hist(df[df['label'] == 0]['word_count'], bins=30, range=(0, 60), alpha=0.6, label='Ham', color='#10b981', density=True)
                ax_word.hist(df[df['label'] == 1]['word_count'], bins=30, range=(0, 60), alpha=0.6, label='Spam', color='#ef4444', density=True)
                
                ax_word.set_xlabel('Word Count', color='#ECECF1')
                ax_word.tick_params(colors='#ECECF1')
                ax_word.legend(facecolor='#0E1117', edgecolor=(1.0, 1.0, 1.0, 0.15), labelcolor='#ECECF1')
                ax_word.spines['top'].set_visible(False)
                ax_word.spines['right'].set_visible(False)
                ax_word.spines['left'].set_color((1.0, 1.0, 1.0, 0.15))
                ax_word.spines['bottom'].set_color((1.0, 1.0, 1.0, 0.15))
                st.pyplot(fig_word)
        else:
            st.info("Cleaned dataset not found. Please trigger model training first.")
            
    # ---------------- TAB 3: MODEL PERFORMANCE ----------------
    with tab3:
        st.markdown("### Classifier Performance comparison")
        st.markdown("We trained and compared multiple models using **80% training** and **20% testing** splits.")
        
        # Load metrics from JSON
        if os.path.exists("model/comparison_metrics.json"):
            with open("model/comparison_metrics.json", "r") as f:
                metrics = json.load(f)
                
            # Plot models comparison
            fig_comp = plot_comparison(metrics)
            st.pyplot(fig_comp)
            
            st.markdown("---")
            
            col_m1, col_m2 = st.columns([1, 1])
            
            with col_m1:
                st.markdown("#### Primary Classifier Performance metrics")
                # Metrics dataframe table
                data_table = []
                for model_name, val in metrics.items():
                    data_table.append({
                        "Model Classifier": model_name,
                        "Accuracy": f"{val['accuracy']*100:.2f}%",
                        "Precision": f"{val['precision']*100:.2f}%",
                        "Recall": f"{val['recall']*100:.2f}%",
                        "F1 Score": f"{val['f1_score']*100:.2f}%"
                    })
                df_metrics = pd.DataFrame(data_table)
                st.dataframe(df_metrics, use_container_width=True, hide_index=True)
                
                st.markdown("""
                > **💡 Why Precision matters most here:**
                > In spam filtering, **Precision** controls the rate of False Positives. A False Positive means a regular message is falsely labeled as Spam, causing a user to miss potentially critical emails. **Naive Bayes** maintains extremely high precision (low False Positives), which is why it remains a standard algorithm for spam classifiers.
                """)
                
            with col_m2:
                st.markdown("#### Naive Bayes Confusion Matrix Details")
                nb_cm = metrics["Multinomial Naive Bayes"]["confusion_matrix"]
                fig_cm = plot_confusion_matrix(nb_cm, "Naive Bayes")
                st.pyplot(fig_cm)
                
        else:
            st.info("Performance metrics file not found. Please train the models.")
else:
    st.info("⚠️ Please run the training pipeline using the button in the sidebar to download the SMS Spam Collection dataset and train the classification models.")
