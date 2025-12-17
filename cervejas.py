# %%
import pandas as pd
df = pd.read_excel("data/dados_cerveja.xlsx")
df.head()

# %%
from sklearn import tree
model = tree.DecisionTreeClassifier(random_state=42)

# %%
features = ['temperatura', 'copo', 'espuma', 'cor']
target = 'classe'

# %%
df[features] = df[features].replace({
    "mud": 1, "pint": 2,
    "sim": 1, "não": 0,
    "clara": 1, "escura": 0
})

df[features]

# %%
model.fit(X=df[features], y=df[target])
# %%
model.predict([[-5, 1, 0, 1]])

# %%
import matplotlib.pyplot as plt
plt.figure(dpi=400)
tree.plot_tree(model,
                feature_names=features,
                class_names=model.classes_,
                filled=True)