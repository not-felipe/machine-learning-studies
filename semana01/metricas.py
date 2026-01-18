# %%
import pandas as pd

url = "https://docs.google.com/spreadsheets/d/1YQBQ3bu1TCmgrRch1gzW5O4Jgc8huzUSr7VUkxg0KIw/export?gid=283387421&format=csv"

df = pd.read_csv(url)
df.head()
# %%
df.replace({'Sim': 1, 'Não': 0}, inplace=True)

num_vars = [
    "Curte games?",
    "Curte futebol?",
    "Curte livros?",
    "Curte jogos de tabuleiro?",
    "Curte jogos de fórmula 1?",
    "Curte jogos de MMA?",
    "Idade"
]

dummy_vars = [
    "Como conheceu o Téo Me Why?",
    "Quantos cursos acompanhou do Téo Me Why?",
    "Estado que mora atualmente", 
    "Área de Formação",
    "Tempo que atua na área de dados",
    "Posição da cadeira (senioridade)"
]

df_analise = pd.get_dummies(df[dummy_vars]).astype(int)

df_analise[num_vars] = df[num_vars].copy()
df_analise.head()
df_analise['Feliz'] = df['Você se considera uma pessoa feliz?'].copy()

df_analise.columns
# %%
features = df_analise.columns[:-1].tolist()
X = df_analise[features]
y = df_analise["Feliz"]

from sklearn import tree
from sklearn import naive_bayes
from sklearn import linear_model

arvore = tree.DecisionTreeClassifier(random_state=42,
                                     min_samples_leaf=5)

arvore.fit(X, y)

naive = naive_bayes.GaussianNB()
naive.fit(X, y)

reg = linear_model.LogisticRegression(penalty=None, fit_intercept=True)
reg.fit(X, y)
# %%

arvore_predict = arvore.predict(X)

df_predict = df_analise[['Feliz']].copy()
df_predict['predict_arvore'] = arvore_predict
df_predict['proba_arvore'] = arvore.predict_proba(X)[:, 1]

naive_predict = naive.predict(X)
df_predict['predict_naive'] = naive_predict
df_predict['proba_naive'] = naive.predict_proba(X)[:, 1]

reg_predict = reg.predict(X)
df_predict['predict_reg'] = reg_predict
df_predict['proba_reg'] = reg.predict_proba(X)[:, 1]

# %%
from sklearn import metrics

acc_arvore = metrics.accuracy_score(df_predict['Feliz'], df_predict['predict_arvore'])
precisao_arvore = metrics.precision_score(df_predict['Feliz'], df_predict['predict_arvore'])
recall_arvore = metrics.recall_score(df_predict['Feliz'], df_predict['predict_arvore'])
roc_arvore = metrics.roc_curve(df_predict['Feliz'], df_predict['proba_arvore'])
auc_arvore = metrics.roc_auc_score(df_predict['Feliz'], df_predict['proba_arvore'])

acc_naive = metrics.accuracy_score(df_predict['Feliz'], df_predict['predict_naive'])
precisao_naive = metrics.precision_score(df_predict['Feliz'], df_predict['predict_naive'])
recall_naive = metrics.recall_score(df_predict['Feliz'], df_predict['predict_naive'])
roc_naive = metrics.roc_curve(df_predict['Feliz'], df_predict['proba_naive'])
auc_naive = metrics.roc_auc_score(df_predict['Feliz'], df_predict['proba_naive'])

acc_reg = metrics.accuracy_score(df_predict['Feliz'], df_predict['predict_reg'])
precisao_reg = metrics.precision_score(df_predict['Feliz'], df_predict['predict_reg'])
recall_reg = metrics.recall_score(df_predict['Feliz'], df_predict['predict_reg'])
roc_reg = metrics.roc_curve(df_predict['Feliz'], df_predict['proba_reg'])
auc_reg = metrics.roc_auc_score(df_predict['Feliz'], df_predict['proba_reg'])

# %%
import matplotlib.pyplot as plt

plt.figure(dpi=400)

plt.plot(roc_arvore[0], roc_arvore[1], 'o-')
plt.plot(roc_naive[0], roc_naive[1], 'o-')
plt.plot(roc_reg[0], roc_reg[1], 'o-')
plt.grid(True)
plt.xlabel('1 - Especificidade')
plt.ylabel('Recall')
plt.title('ROC Curve - Árvore de Decisão')

plt.legend([f"Árvore: {auc_arvore:.2f}", f"Naive: {auc_naive:.2f}", f"Reg: {auc_reg:.2f}"])

# %%

pd.Series({"model": reg, "features": features}).to_pickle("model_feliz.pkl")
