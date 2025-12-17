# %% 
import pandas as pd

df = pd.read_parquet("data/dados_clones.parquet")
df.head()

# %%
from sklearn import tree
arvore = tree.DecisionTreeClassifier(random_state=42)

df["General Jedi encarregado"].unique
df.rename(columns={'Status ': 'Status'}, inplace=True)
# %%
y = df["Status"]
features = ["Massa(em kilos)", "Estatura(cm)"]
X = df[features]
y.unique()

# %%
y = y.replace({
    'Apto': 1, 'Defeituoso': 0
})

# %%
arvore.fit(X, y)

# %%
arvore.predict([[80, 180]])

# %%
import matplotlib.pyplot as plt

plt.figure(dpi=400)
tree.plot_tree(arvore,
               feature_names=features,
               class_names=['Defeituoso', 'Apto'],
               filled=True,
               max_depth=3)