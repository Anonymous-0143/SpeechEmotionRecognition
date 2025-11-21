import streamlit as st
import librosa
import numpy as np
import tensorflow as tf
import pickle
import matplotlib.pyplot as plt
import librosa.display
import os

# Load model and label encoder
@st.cache_resource
def load_model_and_encoder():
    model_path = "models/emotion_model.h5"
    encoder_path = "models/label_encoder.pkl"
    
    if not os.path.exists(model_path) or not os.path.exists(encoder_path):
        return None, None
        
    model = tf.keras.models.load_model(model_path)
    with open(encoder_path, "rb") as f:
        lb = pickle.load(f)
    return model, lb

def extract_features(audio_file):
    try:
        audio, sample_rate = librosa.load(audio_file, res_type='kaiser_fast')
        mfccs = librosa.feature.mfcc(y=audio, sr=sample_rate, n_mfcc=40)
        mfccs_processed = np.mean(mfccs.T, axis=0)
        return mfccs_processed, audio, sample_rate
    except Exception as e:
        st.error(f"Error processing audio: {e}")
        return None, None, None

st.set_page_config(page_title="Speech Emotion Recognition", layout="wide")

st.title("Speech Emotion Recognition")
st.write("Upload an audio file to detect the emotion.")

model, lb = load_model_and_encoder()

if model is None:
    st.warning("Model not found. Please train the model first.")
else:
    uploaded_file = st.file_uploader("Choose a WAV file", type="wav")

    if uploaded_file is not None:
        st.audio(uploaded_file, format='audio/wav')
        
        if st.button("Analyze Emotion"):
            with st.spinner("Analyzing..."):
                # Extract features
                features, audio, sr = extract_features(uploaded_file)
                
                if features is not None:
                    # Reshape for model (1, 40, 1)
                    features = np.expand_dims(features, axis=0)
                    features = np.expand_dims(features, axis=2)
                    
                    # Predict
                    prediction = model.predict(features)
                    predicted_index = np.argmax(prediction)
                    predicted_emotion = lb.inverse_transform([predicted_index])[0]
                    confidence = prediction[0][predicted_index]
                    
                    # Display results
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        st.success(f"Predicted Emotion: **{predicted_emotion.upper()}**")
                        st.info(f"Confidence: {confidence*100:.2f}%")
                        
                        # Display probabilities
                        st.write("Class Probabilities:")
                        probs = {lb.inverse_transform([i])[0]: prediction[0][i] for i in range(len(prediction[0]))}
                        st.bar_chart(probs)
                        
                    with col2:
                        st.write("Waveform:")
                        fig, ax = plt.subplots()
                        librosa.display.waveshow(audio, sr=sr, ax=ax)
                        st.pyplot(fig)
                        
                        st.write("Spectrogram:")
                        fig2, ax2 = plt.subplots()
                        S = librosa.feature.melspectrogram(y=audio, sr=sr)
                        S_dB = librosa.power_to_db(S, ref=np.max)
                        img = librosa.display.specshow(S_dB, x_axis='time', y_axis='mel', sr=sr, ax=ax2)
                        fig2.colorbar(img, ax=ax2, format='%+2.0f dB')
                        st.pyplot(fig2)
