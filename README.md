# 🎓 Pipeline Completo de Machine Learning para Indicação de Graduação

Este projeto consiste em um pipeline completo de Machine Learning desenvolvido para recomendar a graduação mais adequada para uma pessoa com base em suas preferências, perfil acadêmico e interesses.

O dataset foi fornecido, e gerado artificialmente, pelo professor para fins acadêmicos e contém informações pessoais e níveis de interesse em diferentes áreas do conhecimento.

O projeto contempla todas as etapas de um fluxo real de ML, desde o pré-processamento até o deploy da aplicação.

## 🎯 Objetivo
- Construir um pipeline completo de Machine Learning
- Realizar análise exploratória dos dados
- Aplicar feature engineering
- Treinar e comparar múltiplos modelos
- Otimizar hiperparâmetros
- Rastrear experimentos com MLflow
- Realizar deploy web com Streamlit

## 🛠️ Tecnologias utilizadas
- Python
- Pandas
- NumPy
- Scikit-learn
- LightGBM
- XGBoost
- CatBoost
- MLflow
- Streamlit
- Hugging Face Spaces

## 📊 Etapas do projeto
- Tratamento dos dados
- Normalização
- Label Encoding
- Tratamento de outliers
- Balanceamento com SMOTE
- Análise exploratória (EDA)
- Feature Engineering
- Treinamento e comparação de modelos
- GridSearch + Cross Validation
- Avaliação por métricas
- Deploy do modelo

## 🤖 Modelos testados
- Random Forest
- Gradient Boosting
- Extra Trees
- XGBoost
- LightGBM
- CatBoost
- SVM
- KNN
- Regressão Logística

## 📈 Métricas utilizadas
- Accuracy
- F1-score
- Balanced Accuracy
- Confusion Matrix
- Classification Report

## 🧠 Feature Engineering
Foram criadas variáveis derivadas para melhorar a capacidade preditiva do modelo, incluindo:

- Perfis agregados (STEM, Humanas, Biológicas, Criativo, Negócios)
- Diferenças entre perfis
- Média e variância dos interesses
- Contagem de interesses altos e baixos
- Features de interação

## 🚀 Deploy
A aplicação foi disponibilizada em interface web utilizando **Streamlit**, permitindo que o usuário preencha um questionário e receba a recomendação da graduação ideal.

## 🌐 Aplicação
Hugging Face Spaces:  
https://huggingface.co/spaces/CarolACDR/Gradfinal

## 📌 Resultado
O projeto demonstra a construção de um pipeline de ML ponta a ponta, com foco em boas práticas de modelagem, rastreabilidade dos experimentos e deploy de solução interativa.
