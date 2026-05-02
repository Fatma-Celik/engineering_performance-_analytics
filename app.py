
import os
import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Yazılım Geliştirme Verimliliği ve Sağlık Analizi",
    page_icon="💻",
    layout="wide"
)

ARTIFACT_DIR = "artifacts"

REQUIRED_FILES = [
    "best_classifier.joblib",
    "cluster_preprocessor.joblib",
    "kmeans_model.joblib",
    "persona_mapping.json",
    "bug_regressor.joblib",
    "sleep_regressor.joblib",
    "metadata.json",
]

def check_artifacts():
    missing = [f for f in REQUIRED_FILES if not os.path.exists(os.path.join(ARTIFACT_DIR, f))]
    return missing

def load_artifacts():
    classifier = joblib.load(os.path.join(ARTIFACT_DIR, "best_classifier.joblib"))
    cluster_preprocessor = joblib.load(os.path.join(ARTIFACT_DIR, "cluster_preprocessor.joblib"))
    kmeans_model = joblib.load(os.path.join(ARTIFACT_DIR, "kmeans_model.joblib"))
    bug_regressor = joblib.load(os.path.join(ARTIFACT_DIR, "bug_regressor.joblib"))
    sleep_regressor = joblib.load(os.path.join(ARTIFACT_DIR, "sleep_regressor.joblib"))
    with open(os.path.join(ARTIFACT_DIR, "persona_mapping.json"), "r", encoding="utf-8") as f:
        persona_mapping = json.load(f)
    with open(os.path.join(ARTIFACT_DIR, "metadata.json"), "r", encoding="utf-8") as f:
        metadata = json.load(f)
    return classifier, cluster_preprocessor, kmeans_model, bug_regressor, sleep_regressor, persona_mapping, metadata

def calculate_risk(coffee_mg: float, sleep_hours: float):
    coffee_score = min(max(coffee_mg / 600.0, 0), 1)
    sleep_penalty = min(max((7.0 - sleep_hours) / 4.0, 0), 1)
    ratio_penalty = min(max((coffee_mg / max(sleep_hours, 0.1)) / 120.0, 0), 1)

    risk_score = 100 * (0.45 * coffee_score + 0.35 * sleep_penalty + 0.20 * ratio_penalty)

    if risk_score < 35:
        risk_label = "Düşük Risk"
    elif risk_score < 65:
        risk_label = "Orta Risk"
    else:
        risk_label = "Yüksek Risk"

    return round(risk_score, 1), risk_label

def badge_html(text, background="#eef2ff", color="#1e3a8a"):
    return f"""
    <div style="
        display:inline-block;
        padding:8px 14px;
        border-radius:999px;
        background:{background};
        color:{color};
        font-weight:600;
        font-size:15px;
        margin-top:4px;
        margin-bottom:4px;
    ">
        {text}
    </div>
    """

missing_files = check_artifacts()

st.title("💻 Yapay Zeka Destekli Yazılım Geliştirme Verimliliği ve Sağlık Analizi")


if missing_files:
    st.error(
        "Gerekli model dosyaları bulunamadı. Önce notebook dosyasını çalıştırıp "
        "`artifacts/` klasörünü oluşturmalısın.\n\nEksik dosyalar:\n- " + "\n- ".join(missing_files)
    )
    st.stop()

classifier, cluster_preprocessor, kmeans_model, bug_regressor, sleep_regressor, persona_mapping, metadata = load_artifacts()

input_features = metadata["input_features"]
sleep_features = metadata["sleep_features"]

with st.sidebar:
    st.header("Girdi Değerleri")
    hours_coding = st.slider("Kodlama süresi (saat)", 0.0, 12.0, 8.0, 0.1)
    coffee_intake_mg = st.slider("Kahve tüketimi (mg)", 0, 600, 300, 10)
    sleep_hours = st.slider("Uyku süresi (saat)", 3.0, 10.0, 5.0, 0.1)
    distractions = st.slider("Dikkat dağıtıcı olay sayısı", 0, 15, 3, 1)
    commits = st.slider("Commit sayısı", 0, 30, 8, 1)
    ai_usage_hours = st.slider("AI kullanım süresi (saat)", 0.0, 8.0, 3.0, 0.1)
    cognitive_load = st.slider("Zihinsel yük seviyesi", 1.0, 10.0, 7.0, 0.1)

    predict_btn = st.button("Tahmin Et", use_container_width=True)

sample_df = pd.DataFrame([{
    "hours_coding": hours_coding,
    "coffee_intake_mg": coffee_intake_mg,
    "sleep_hours": sleep_hours,
    "distractions": distractions,
    "commits": commits,
    "ai_usage_hours": ai_usage_hours,
    "cognitive_load": cognitive_load
}])

if predict_btn:
    class_pred = int(classifier.predict(sample_df)[0])
    class_proba = float(classifier.predict_proba(sample_df)[0, 1])
    success_label = "Başarılı" if class_pred == 1 else "Başarısız"

    cluster_ready = cluster_preprocessor.transform(sample_df[input_features])
    cluster_id = str(int(kmeans_model.predict(cluster_ready)[0]))
    persona_label = persona_mapping.get(cluster_id, f"Persona #{cluster_id}")

    predicted_bugs = max(0.0, float(bug_regressor.predict(sample_df[input_features])[0]))
    sleep_input = sample_df[sleep_features]
    expected_sleep = max(0.0, float(sleep_regressor.predict(sleep_input)[0]))

    risk_score, risk_label = calculate_risk(coffee_intake_mg, sleep_hours)

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Tahmini Başarı", success_label)
    col2.metric("Başarı Olasılığı", f"%{class_proba * 100:.1f}")
    col3.metric("Persona", persona_label)
    col4.metric("Risk Skoru", f"{risk_score:.1f} / 100")

    st.progress(int(round(class_proba * 100)))

    st.markdown("### Sonuç Özeti")
    left, right = st.columns([1.2, 1])

    with left:
        st.markdown(badge_html(f"Başarı durumu: {success_label}",
                               "#dcfce7" if class_pred == 1 else "#fee2e2",
                               "#166534" if class_pred == 1 else "#991b1b"),
                    unsafe_allow_html=True)
        st.markdown(badge_html(f"Persona: {persona_label}", "#ede9fe", "#5b21b6"), unsafe_allow_html=True)
        st.markdown(badge_html(f"Kafein-Uyku Riski: {risk_label}", "#fef3c7", "#92400e"), unsafe_allow_html=True)

        st.markdown(
            f"""
            **Model yorumu**

            - Bu kullanıcı için tahmini başarı olasılığı **%{class_proba * 100:.1f}**
            - Davranış örüntüsü açısından kullanıcı **{persona_label}** grubuna yakın
            - Kafein ve uyku ilişkisine göre risk düzeyi **{risk_label}**
            """
        )

    with right:
        st.markdown("### Ek Analiz")
        st.info(f"Tahmini bug sayısı: **{predicted_bugs:.2f}**")
        st.info(f"Alışkanlıklara göre beklenen uyku: **{expected_sleep:.2f} saat**")

        delta_sleep = sleep_hours - expected_sleep
        if delta_sleep >= 0.75:
            st.success("Girilen uyku süresi, modelin beklediği seviyenin üstünde.")
        elif delta_sleep <= -0.75:
            st.warning("Girilen uyku süresi, modelin beklediği seviyenin altında.")
        else:
            st.write("Girilen uyku süresi, model beklentisine yakın.")

    st.markdown("### Girdi Özeti")
    st.dataframe(sample_df, use_container_width=True)

else:
    st.markdown(
        """
        Bu uygulama şunları üretir:

        - **Tahmini başarı**: Başarılı / Başarısız
        - **Başarı olasılığı**
        - **Persona kümesi**
        - **Kafein-uyku risk skoru**
        - **Ek analiz**: Tahmini bug sayısı ve beklenen uyku süresi

        Soldaki panelden değerleri girip **Tahmin Et** butonuna basabilirsin.
        """
    )
