import streamlit as st
import pathlib
import platform
import requests
import os

# --- התיקון הקריטי ל-FastAI ב-Streamlit ---
# זה גורם למערכת להתעלם מהבדלים בנתיבים של מערכות הפעלה
plt = platform.system()
if plt == 'Linux':
    pathlib.WindowsPath = pathlib.PosixPath

from fastai.vision.all import *

# הלינק למודל שלך
MODEL_URL = "https://huggingface.co/itamar123454/galaxy1234/resolve/main/galaxy_model_final.pkl"
MODEL_FILE = "galaxy_model_final.pkl"

@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_FILE):
        with st.spinner("מוריד את המודל..."):
            response = requests.get(MODEL_URL)
            with open(MODEL_FILE, "wb") as f:
                f.write(response.content)
    
    # טעינת המודל - אחרי שהגדרנו את pathlib למעלה, זה יעבוד!
    return load_learner(MODEL_FILE)

st.title("Galaxy Morphological Classifier")

try:
    with st.spinner("טוען את המודל..."):
        learn = load_model()
    st.success("המודל נטען בהצלחה!")

    uploaded_file = st.file_uploader("בחר תמונה של גלקסיה...", type=["jpg", "png", "jpeg"])
    if uploaded_file is not None:
        img = PILImage.create(uploaded_file)
        st.image(img, caption='התמונה שהועלתה', use_column_width=True)
        
        # חיזוי
        pred, pred_idx, probs = learn.predict(img)
        st.write(f"### החיזוי הוא: {pred}")
        st.write(f"רמת בטחון: {probs[pred_idx]:.4f}")

except Exception as e:
    st.error(f"שגיאה בטעינת המודל: {e}")
    st.write("אם השגיאה נמשכת, וודא שהעלית את הקובץ galaxy_model_final.pkl ל-Hugging Face.")