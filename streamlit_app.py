import streamlit as st
import requests
import os

# Ensure BACKEND_URL always ends with exactly one '/'
BACKEND_URL = os.getenv("BACKEND_URL", "https://mlops-backend-xpbe.onrender.com/").rstrip("/") + "/"

st.title("🌸 Iris Species Classifier")
st.markdown("### A simple tool to classify Iris flowers based on their measurements")

# Input form
st.header("🔬 Enter Iris Measurements")
st.markdown("Enter the measurements of your Iris flower:")

sepal_len = st.number_input("Sepal Length (cm)", min_value=4.0, max_value=8.0, value=5.1, step=0.1)
sepal_wid = st.number_input("Sepal Width (cm)", min_value=2.0, max_value=4.5, value=3.5, step=0.1)
petal_len = st.number_input("Petal Length (cm)", min_value=1.0, max_value=7.0, value=1.4, step=0.1)
petal_wid = st.number_input("Petal Width (cm)", min_value=0.1, max_value=2.5, value=0.2, step=0.1)

if st.button("🔍 Classify Iris Species", type="primary"):
    payload = {"features": [sepal_len, sepal_wid, petal_len, petal_wid]}
    
    try:
        with st.spinner("🔍 Analyzing your Iris flower..."):
            resp = requests.post(f"{BACKEND_URL}predict", json=payload, timeout=10)
            resp.raise_for_status()
            data = resp.json()
        
        if "error" in data:
            st.error(f"❌ Backend Error: {data['error']}")
        else:
            # Display prediction results
            prediction = data.get('prediction', [0])[0]
            probabilities = data.get('probability', [[]])[0]
            
            # Map prediction to species names
            species_names = ['Iris Setosa', 'Iris Versicolor', 'Iris Virginica']
            predicted_species = species_names[prediction] if prediction < len(species_names) else f"Class {prediction}"
            
            # Display main prediction
            st.success(f"🌸 **Predicted Species: {predicted_species}**")
            
            # Display confidence
            if probabilities:
                max_prob = max(probabilities)
                confidence = max_prob * 100
                st.info(f"🎯 **Confidence: {confidence:.1f}%**")
                
                # Display all probabilities
                st.subheader("📊 Prediction Probabilities")
                for i, prob in enumerate(probabilities):
                    species = species_names[i] if i < len(species_names) else f"Class {i}"
                    percentage = prob * 100
                    st.write(f"• {species}: {percentage:.1f}%")
    
    except requests.exceptions.RequestException as e:
        st.error(f"❌ Connection Error: {e}")
    except Exception as e:
        st.error(f"❌ Unexpected Error: {e}")

# Sidebar with backend status
with st.sidebar:
    st.header("📊 System Status")
    
    try:
        health_resp = requests.get(f"{BACKEND_URL}health", timeout=5)
        if health_resp.status_code == 200:
            health_data = health_resp.json()
            if health_data.get("status") == "ok":
                st.success("✅ Backend: Connected")
                st.success("✅ Model: Ready")
            else:
                st.warning("⚠️ Backend: Degraded")
        else:
            st.error("❌ Backend: Unavailable")
    except:
        st.error("❌ Backend: Not reachable")

# Footer
st.markdown("---")
st.markdown("### ℹ️ About This Application")
st.markdown("""
This application uses a machine learning model to classify Iris flowers into three species:
- **Iris Setosa**: Typically has shorter petals and wider sepals  
- **Iris Versicolor**: Medium-sized petals and sepals  
- **Iris Virginica**: Usually has longer petals and narrower petals  

The model uses logistic regression to provide accurate predictions with confidence scores.
""")
