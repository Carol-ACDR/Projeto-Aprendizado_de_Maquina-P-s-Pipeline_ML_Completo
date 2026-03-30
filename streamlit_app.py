import streamlit as st
import pandas as pd
import numpy as np
import joblib

# 1. CONFIGURAÇÃO DA PÁGINA
st.set_page_config(page_title="Descubra Grad!", page_icon="🎓")

# 2. CARREGAR ASSETS (MODELO, ENCODER, SCALER)
@st.cache_resource
def load_assets():
    # Certifique-se de que esses arquivos estão na mesma pasta que este app.py
    model = joblib.load('modelo_lgbm_sem_outliers_iqr.pkl')
    le_area = joblib.load('label_encoder_area.pkl')
    le_target = joblib.load('label_encoder_target.pkl') # Adicione este!
    return model, le_area, le_target

model, le_area, le_target = load_assets()

try:
    model, le_area, le_target = load_assets()
except Exception as e:
    st.error(f"Erro ao carregar arquivos do modelo: {e}")
    st.stop()

# 3. LISTA OFICIAL DE COLUNAS (A ordem exata que o modelo espera)
COLUNAS_OFICIAIS = [
    'Idade', 'Curso_Tecnico', 'Anos_Para_Formar', 'Gosta_Matematica', 
    'Gosta_Programacao', 'Gosta_Biologia', 'Gosta_Fisica', 'Gosta_Quimica', 
    'Gosta_Arte_Design', 'Gosta_Comunicacao', 'Gosta_Negocios', 
    'Gosta_Historia', 'Gosta_Geografia', 'perfil_STEM', 'perfil_Humanas', 
    'perfil_Biologicas', 'perfil_Criativo', 'perfil_Negocios', 
    'dif_STEM_vs_Humanas', 'dif_STEM_vs_Biologicas', 'dif_Humanas_vs_Negocios', 
    'dif_Criativo_vs_STEM', 'media_interesses', 'variancia_interesses', 
    'max_interesse', 'min_interesse', 'amplitude_interesses', 
    'qtd_interesses_altos', 'qtd_interesses_baixos', 'tecnico_x_STEM', 
    'tecnico_x_Humanas', 'tecnico_x_Biologicas', 'idade_x_STEM', 
    'idade_x_Humanas', 'tempo_x_STEM', 'tempo_x_Humanas', 
    'area_0', 'area_1', 'area_2', 'area_3', 'area_4', 'area_5', 
    'area_6', 'area_7', 'area_8', 'area_9'
]

# --- INTERFACE ---
st.title("🎓 Descubra Grad!")
st.subheader("Em dúvida quanto sua graduação? Descubra agora!")
st.info("Atenção: Os dados e predições são baseados em dados fictícios para fins acadêmicos.")

# --- FORMULÁRIO ---
with st.form("questionario"):
    col1, col2 = st.columns(2)
    
    with col1:
        idade_input = st.text_input("Idade", placeholder="Ex: 20")
        curso_tecnico = st.selectbox("Possui Curso Técnico?", ["Não", "Sim"])
        anos_formar = st.text_input("Em quantos anos gostaria de se formar?", placeholder="3 a 7")

    st.write("### Suas Preferências (Nível de interesse de 1 a 5)")
    cols_pref = st.columns(2)
    interesses = {}
    lista_gostos = ["Matematica", "Programacao", "Biologia", "Fisica", "Quimica",
                    "Arte_Design", "Comunicacao", "Negocios", "Historia", "Geografia"]
    
    for i, gosto in enumerate(lista_gostos):
        with cols_pref[i % 2]:
            interesses[f"Gosta_{gosto}"] = st.selectbox(f"{gosto.replace('_', ' ')}", [1, 2, 3, 4, 5], index=2)

    submit = st.form_submit_button("Gerar Indicação")

# --- LÓGICA DE PREDICÃO ---
if submit:
    erro = False
    # Validações Básicas
    try:
        idade = int(idade_input)
        anos = int(anos_formar)
        if not (10 <= idade <= 120):
            st.error("Idade inválida (Mínimo 10 anos máximo 120).")
            erro = True
        if not (3 <= anos <= 7):
            st.error("Tempo de formação deve ser entre 3 e 7 anos.")
            erro = True
    except:
        st.error("Preencha idade e anos com números válidos.")
        erro = True

    if not erro:
        # 1. Criar DataFrame base
        df_user = pd.DataFrame([{
            "Idade": idade,
            "Curso_Tecnico": 1 if curso_tecnico == "Sim" else 0,
            "Anos_Para_Formar": anos,
            **interesses
        }])

        # 2. FEATURE ENGINEERING
        # Perfis
        df_user["perfil_STEM"] = df_user["Gosta_Matematica"] + df_user["Gosta_Programacao"] + df_user["Gosta_Fisica"] + df_user["Gosta_Quimica"]
        df_user["perfil_Humanas"] = df_user["Gosta_Historia"] + df_user["Gosta_Geografia"] + df_user["Gosta_Comunicacao"]
        df_user["perfil_Biologicas"] = df_user["Gosta_Biologia"] + df_user["Gosta_Quimica"]
        df_user["perfil_Criativo"] = df_user["Gosta_Arte_Design"]
        df_user["perfil_Negocios"] = df_user["Gosta_Negocios"] + df_user["Gosta_Comunicacao"]

        # Diferenças
        df_user["dif_STEM_vs_Humanas"] = df_user["perfil_STEM"] - df_user["perfil_Humanas"]
        df_user["dif_STEM_vs_Biologicas"] = df_user["perfil_STEM"] - df_user["perfil_Biologicas"]
        df_user["dif_Humanas_vs_Negocios"] = df_user["perfil_Humanas"] - df_user["perfil_Negocios"]
        df_user["dif_Criativo_vs_STEM"] = df_user["perfil_Criativo"] - df_user["perfil_STEM"]

        # Stats
        col_gostos = [c for c in df_user.columns if c.startswith("Gosta_")]
        df_user["media_interesses"] = df_user[col_gostos].mean(axis=1)
        df_user["variancia_interesses"] = df_user[col_gostos].var(axis=1)
        df_user["max_interesse"] = df_user[col_gostos].max(axis=1)
        df_user["min_interesse"] = df_user[col_gostos].min(axis=1)
        df_user["amplitude_interesses"] = df_user["max_interesse"] - df_user["min_interesse"]
        df_user["qtd_interesses_altos"] = (df_user[col_gostos] >= 4).sum(axis=1)
        df_user["qtd_interesses_baixos"] = (df_user[col_gostos] <= 2).sum(axis=1)

        # Interações
        df_user["tecnico_x_STEM"] = df_user["Curso_Tecnico"] * df_user["perfil_STEM"]
        df_user["tecnico_x_Humanas"] = df_user["Curso_Tecnico"] * df_user["perfil_Humanas"]
        df_user["tecnico_x_Biologicas"] = df_user["Curso_Tecnico"] * df_user["perfil_Biologicas"]
        df_user["idade_x_STEM"] = df_user["Idade"] * df_user["perfil_STEM"]
        df_user["idade_x_Humanas"] = df_user["Idade"] * df_user["perfil_Humanas"]
        df_user["tempo_x_STEM"] = df_user["Anos_Para_Formar"] * df_user["perfil_STEM"]
        df_user["tempo_x_Humanas"] = df_user["Anos_Para_Formar"] * df_user["perfil_Humanas"]

        # 3. AREA DUMMIES
        area_favorita = df_user[col_gostos].idxmax(axis=1).values[0]
        # Aqui usamos o label encoder que você salvou no notebook!
        idx_area = le_area.transform([area_favorita])[0]
        
        for i in range(10):
            df_user[f"area_{i}"] = 1 if i == idx_area else 0

        # 4. FINALIZAR (Reordenar colunas e Escalonar)
        df_ready = df_user[COLUNAS_OFICIAIS]

        # 5. PREDICAO
        pred = model.predict(df_ready)
        
        st.balloons()
        st.markdown("### A graduação indicada para você é:")
        curso_final = le_target.inverse_transform(pred)[0] # Transforma o número em nome
        st.success(f"✨ **{curso_final}**")