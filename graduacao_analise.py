# -*- coding: utf-8 -*-
"""
<h1><b>Pós-Graduação em Inteligência Artificial Aplicada</b></h1>



<h2>Unidade Curricular : Aprendizado de Máquina</h2>



<h2>Professor : Régis Cardoso</h2>



<h1><b>Desafio 3 <b></h1>

---

**Temática**: Análise de tendência de Graduação

**Alunos**: Ana Carolina Dutra Ramos, Camila Gois de Jesus, Guilherme Magalhães Júnior

**Data**: 19/03/2026


---

#Importações
"""

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import f_classif
from sklearn.preprocessing import LabelEncoder

df = pd.read_csv("dataset_graduacao_indicada.csv")

df.head()

"""#EDA"""

df.info()

df.duplicated().sum()

df.describe()

df['Graduacao_Indicada'].value_counts()

df_mat5 = df[df['Gosta_Biologia'] == 5]

df_mat5 = df[df['Gosta_Matematica'] == 5]

df_mat5['Graduacao_Indicada'].value_counts()

preferencias_cols = [col for col in df.columns if col.startswith('Gosta_')]

df_melted = df.melt(id_vars=['Graduacao_Indicada'],
                    value_vars=preferencias_cols,
                    var_name='Materia',
                    value_name='Nivel_Interesse')

# 2. Criando o gráfico
plt.figure(figsize=(15, 10))
sns.set_theme(style="whitegrid")

# Usamos o catplot para criar um boxplot para cada matéria
g = sns.catplot(
    data=df_melted,
    x='Nivel_Interesse',
    y='Graduacao_Indicada',
    col='Materia',
    kind='box',
    col_wrap=3, # Quantidade de gráficos por linha
    palette='Set2',
    height=4,
    aspect=1.5
)

g.set_titles("{col_name}")
g.savefig("Analise/boxplot_materias.png")
plt.close()

# Listando as colunas por tipo
cols_numericas = ['Idade', 'Anos_Para_Formar']
cols_preferencias = [col for col in df.columns if col.startswith('Gosta_')]
todas_analise = cols_numericas + cols_preferencias + ['Curso_Tecnico']

# Configurando o layout da figura (ex: 4 colunas por linha)
n_cols = 3
n_rows = (len(todas_analise) + n_cols - 1) // n_cols
fig, axes = plt.subplots(n_rows, n_cols, figsize=(18, 5 * n_rows))
axes = axes.flatten()

for i, col in enumerate(todas_analise):
    if col == 'Curso_Tecnico':
        # Para curso técnico, vemos a contagem de Sim/Não por Graduação
        sns.countplot(data=df, y='Graduacao_Indicada', hue='Curso_Tecnico', ax=axes[i])
    else:
        # Para as demais, usamos boxplot para ver a distribuição
        sns.boxplot(data=df, x=col, y='Graduacao_Indicada', ax=axes[i], palette="Set3")

    axes[i].set_title(f'Distribuição de {col}', fontsize=12)
    axes[i].set_xlabel('')
    axes[i].set_ylabel('')

# Remove eixos vazios se sobrarem
for j in range(i + 1, len(axes)):
    fig.delaxes(axes[j])

plt.tight_layout()
g.savefig("Analise/todososgraficos.png")
plt.close()

# Exemplo: Ver quem está em História mas odeia Geografia (nota <= 2)
ruido = df[(df['Graduacao_Indicada'] == 'Licenciatura em Geografia') & (df['Gosta_Geografia'] <= 2)]
ruido.count()

# Exemplo: Ver quem está em História mas odeia História (nota <= 2)
ruido = df[(df['Graduacao_Indicada'] == 'Licenciatura em História') & (df['Gosta_Historia'] <= 2)]
ruido.count()


le = LabelEncoder()
df['Graduacao_Encoded'] = le.fit_transform(df['Graduacao_Indicada'])

correlacoes = df.corr(numeric_only=True)['Graduacao_Encoded'].sort_values(ascending=False)


plt.figure(figsize=(8,6))
sns.barplot(x=correlacoes.values, y=correlacoes.index)
plt.title('Correlação com a Graduação Indicada')
g.savefig("Analise/corr.png")
plt.close()


df['Curso_Tecnico'] = df['Curso_Tecnico'].map({'Sim': 1, 'Não': 0})
df.drop(columns=['Graduacao_Encoded'])
X = df.drop(['Graduacao_Indicada'], axis=1)
y = df['Graduacao_Indicada']


f_scores, p_values = f_classif(X, y)

resultado = pd.DataFrame({
    'Variavel': X.columns,
    'F_score': f_scores,
    'p_value': p_values
}).sort_values(by='F_score', ascending=False)


plt.figure(figsize=(10,6))
sns.barplot(data=resultado, x='F_score', y='Variavel')
plt.title('Importância das Variáveis (ANOVA)')
g.savefig("Analise/ANOVA.png")
plt.close()

df_grouped = df.groupby('Graduacao_Indicada').mean().iloc[:, 3:] # Pega só as colunas de 1 a 5
plt.figure(figsize=(12, 6))
sns.heatmap(df_grouped, annot=True, cmap='YlGnBu')
plt.title("Média de Interesse por Curso")
g.savefig("Analise/interressepcurso.png")
plt.close()

preferencias = [
    'Gosta_Matematica',
    'Gosta_Programacao',
    'Gosta_Biologia',
    'Gosta_Fisica',
    'Gosta_Quimica',
    'Gosta_Arte_Design',
    'Gosta_Comunicacao',
    'Gosta_Negocios',
    'Gosta_Historia',
    'Gosta_Geografia'
]

df_pref = df[preferencias]

duplicados_pref = df_pref[df_pref.duplicated(subset=preferencias, keep=False)]

colunas = preferencias + ['Curso_Tecnico']

df_pref_tecnico = df[colunas + ['Graduacao_Indicada']]

duplicados_pref_tecnico = df_pref_tecnico[
    df_pref_tecnico.duplicated(subset=colunas, keep=False)
]

duplicados_pref_tecnico.groupby(colunas)['Graduacao_Indicada'].nunique().sort_values(ascending=False)


# copiar df
df_knn = df.copy()

# transformar target em número
le = LabelEncoder()
df_knn['Graduacao_Encoded'] = le.fit_transform(df_knn['Graduacao_Indicada'])

# features (só com preferências)
X = df_knn[[
    'Gosta_Matematica',
    'Gosta_Programacao',
    'Gosta_Biologia',
    'Gosta_Fisica',
    'Gosta_Quimica',
    'Gosta_Arte_Design',
    'Gosta_Comunicacao',
    'Gosta_Negocios',
    'Gosta_Historia',
    'Gosta_Geografia',
    'Curso_Tecnico',
    'Idade',
    'Anos_Para_Formar'
]]
y = df_knn['Graduacao_Encoded']




scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)


knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_scaled, y)

y_pred = knn.predict(X_scaled)

df_knn['Erro'] = (y_pred != y)

ruidos = df_knn[df_knn['Erro'] == True]

print(ruidos)

# Gerando a tendencia de cada curso
cols_gosta = [col for col in df.columns if col.startswith('Gosta_')]
tendencia_cursos = df.groupby('Graduacao_Indicada')[cols_gosta].mean()

print("Tendência de Preferências por Curso (O que é 'Normal'):")
print(tendencia_cursos)

"""Proposta de organização baseado na tendencia:


*   Administração: Gosta de négocios > que o resto.
*   Ciências da computação: Gosta de programação > que o resto(de preferencia matematica alta)
*   Comunicação Social: Comunicação> que o resto
*   Design: Artes maior que o resto
*   Direito: Comunicação + Historia > que o resto
*   Educação Fisica: Biologia --(medias baixas)
*   Engenhaira: Matematia + Fisica (de 4 acima)


1.   Biologia: Bio
2.   Geografia: Geo
3.   Historia: hist
4.   Matematica: Mat


*   Medicina: Biologia+Quimica
*   Odonto Quimica e bio
*   Psico  - comunicação e bio













"""


def separar_ruido_estatistico(df, threshold=2.0):
    # 1. Calcular a mediana de preferências por curso
    cols_gosta = [col for col in df.columns if col.startswith('Gosta_')]
    medianas_por_curso = df.groupby('Graduacao_Indicada')[cols_gosta].median()

    # 2. Função para calcular a "Dissonância"
    # Diferença absoluta entre a resposta do aluno e a mediana do curso dele
    df_analise = df.copy()

    # Criamos uma métrica de erro: quanto maior, mais o aluno foge do padrão do curso
    for col in cols_gosta:
        # Mapeia a mediana correspondente ao curso de cada linha
        mediana_esperada = df_analise['Graduacao_Indicada'].map(medianas_por_curso[col])
        df_analise[f'diff_{col}'] = (df_analise[col] - mediana_esperada).abs()

    # 3. Identificar registros onde a diferença em matérias-chave é muito alta
    # Ex: O aluno deu 1 onde a mediana do curso é 5 (Diferença = 4)
    cols_diff = [c for c in df_analise.columns if c.startswith('diff_')]
    df_analise['erro_total'] = df_analise[cols_diff].sum(axis=1)

    # Definimos como "Suspeito" quem tem um erro acumulado acima de um limite
    # Ou quem tem uma nota oposta à mediana em colunas críticas
    limite_erro = df_analise['erro_total'].quantile(0.90) # Top 10% mais "estranhos"

    df_para_analise = df_analise[df_analise['erro_total'] >= limite_erro].copy()
    df_limpo = df_analise[df_analise['erro_total'] < limite_erro].copy()

    return df_limpo, df_para_analise

df_limpo, df_suspeitos = separar_ruido_estatistico(df)

print(df_suspeitos)

df_limpo['Graduacao_Indicada'].value_counts()


cols_gosta = [col for col in df.columns if col.startswith('Gosta_')]

#  Criando a matriz X apenas com os dados numéricos de preferência
X = df[cols_gosta]

# 3. Configurando o modelo
clf = IsolationForest(contamination=0.05, random_state=42)

# 4. Treinando e prevendo
# O modelo retorna 1 para "Normal" e -1 para "Anomalia"
df['is_anomalia'] = clf.fit_predict(X)

# 5. Separando os DataFrames para sua análise
df_limpo = df[df['is_anomalia'] == 1].drop(columns=['is_anomalia'])
df_suspeitos = df[df['is_anomalia'] == -1].copy()

print(f"Análise concluída!")
print(f"Registros Normais: {len(df_limpo)}")
print(f"Registros Suspeitos (Anomalias): {len(df_suspeitos)}")

# Visualizando os 'estranhos' para entender o critério da IA
df_suspeitos.head()
