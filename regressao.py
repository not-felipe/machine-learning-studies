# %%
import pandas as pd
df = pd.read_excel("data/dados_cerveja_nota.xlsx")
df.head()

# %%
from sklearn import linear_model
from sklearn import tree

X = df[['cerveja']]
y = df['nota']

reg = linear_model.LinearRegression(fit_intercept=True)
reg.fit(X, y)

predict_reg = reg.predict(X.drop_duplicates())

# %%
arvore_full = tree.DecisionTreeRegressor(random_state=42)
arvore_full.fit(X, y)

predict_arvore_full = arvore_full.predict(X.drop_duplicates())

arvore_d2 = tree.DecisionTreeRegressor(max_depth=2,
                                       random_state=42)
arvore_d2.fit(X, y)

predict_arvore_d2 = arvore_d2.predict(X.drop_duplicates())

# %%
a, b = reg.intercept_, reg.coef_[0]
print(f"y = {a} + {b}x") 

# %%
import matplotlib.pyplot as plt

plt.grid(True)
plt.title("Relação Cerveja vs Nota")
plt.xlabel("Cerveja")
plt.ylabel("Nota")
plt.figure(dpi=400)

plt.plot(X['cerveja'], y, 'o')
plt.plot(X.drop_duplicates()['cerveja'], predict_reg, color='red')
plt.plot(X.drop_duplicates()['cerveja'], predict_arvore_full, color='green')
plt.plot(X.drop_duplicates()['cerveja'], predict_arvore_d2, color='purple')

plt.legend(['Observado',
            f'y = {a:.3f} + {b:.3f}x',
            'Árvore Full',
            'Árvore Depth=2'])
# %%
