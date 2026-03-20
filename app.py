import streamlit as st
import pickle

# Load model and vectorizer
model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

# Page config
st.set_page_config(page_title="Spam Detector", page_icon="📧")

# Title and description
st.title("📧 AI Spam Detection System")
st.write("Enter your email content below to check whether it is Spam or Not Spam.")

# Input box
email = st.text_area("✉️ Enter Email Text Here")

# Predict button
if st.button("🔍 Predict"):

    if email.strip() == "":
        st.warning("⚠️ Please enter some text!")
    else:
        # Transform input
        data = vectorizer.transform([email])
        prediction = model.predict(data)

        # Output result
        if prediction[0] == 1:
            st.error("🚫 This is a Spam Email")
        else:
            st.success("✅ This is Not Spam")

# Extra info
st.markdown("---")
st.write("💡 Tip: Try messages like 'Win money now' or 'Meeting at 5 PM'")