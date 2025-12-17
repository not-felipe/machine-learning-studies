# %%
from aux import carregar_dados_excel
import matplotlib.pyplot as plt
import numpy as np

# %%

df = carregar_dados_excel('data/dados_cerveja_nota.xlsx')
df.head()

# %%

df['aprovado'] = (df['nota'] > 5).astype(int)

# %%

plt.plot(df['cerveja'], df['aprovado'], 'o', color='purple')
plt.grid(True)
plt.xlabel('Cerveja')
plt.ylabel('Aprovado')
plt.title('Relação cervejas tomadas e aprovação')

# %%

from sklearn import linear_model
from sklearn import tree
from sklearn import naive_bayes

reg = linear_model.LogisticRegression(penalty=None,
                                      fit_intercept=True)
reg.fit(df[['cerveja']], df['aprovado'])

reg_predict = reg.predict(df[['cerveja']].drop_duplicates())
reg_prob = reg.predict_proba(df[['cerveja']].drop_duplicates())[:, 1]

arvore_full = tree.DecisionTreeClassifier(random_state=42)
arvore_full.fit(df[['cerveja']], df['aprovado'])
arvore_full_predict = arvore_full.predict(df[['cerveja']].drop_duplicates())
arvore_full_proba = arvore_full.predict_proba(df[['cerveja']].drop_duplicates())[:, 1]

arvore_d2 = tree.DecisionTreeClassifier(max_depth=2, random_state=42)
arvore_d2.fit(df[['cerveja']], df['aprovado'])
arvore_d2_predict = arvore_d2.predict(df[['cerveja']].drop_duplicates())
arvore_d2_proba = arvore_d2.predict_proba(df[['cerveja']].drop_duplicates())[:, 1]

nb = naive_bayes.GaussianNB()
nb.fit(df[['cerveja']], df['aprovado'])
nb_predict = nb.predict(df[['cerveja']].drop_duplicates())
nb_proba = nb.predict_proba(df[['cerveja']].drop_duplicates())[:, 1]

plt.figure(dpi=400)
plt.plot(df['cerveja'], df['aprovado'], 'o', color='purple')
plt.grid(True)
plt.xlabel('Cerveja')
plt.ylabel('Aprovado')
plt.title('Relação cervejas tomadas e aprovação')
plt.plot(df['cerveja'].drop_duplicates(),
         reg_predict,
         color='tomato')
plt.plot(df['cerveja'].drop_duplicates(),
         reg_prob,
         color='red')

plt.plot(df['cerveja'].drop_duplicates(),
         nb_predict,
         color='green')
plt.plot(df['cerveja'].drop_duplicates(),
         nb_proba,
         color='black')

plt.plot(df['cerveja'].drop_duplicates(),
         arvore_d2_predict,
         color='orange')
plt.plot(df['cerveja'].drop_duplicates(),
         arvore_d2_proba,
         color='blue') 

plt.hlines(0.5, xmin=0, xmax=9, colors='black', linestyles='--')

plt.legend(["Observação", "Reg Predict", "Reg Proba", 
            "Naive Bayes", "Naive Bayes Proba", 
            "Árvore D2 Predict", "Árvore D2 Proba"])

# %%
