
import pandas as pd
import numpy as np
from pathlib import Path

from sentence_transformers import SentenceTransformer
from sklearn.decomposition import PCA
import umap
import plotly.express as px

from final.catalogo import CatalogoLivros

# Carregar os livros
df = pd.read_csv("gutenberg_books.csv")

# Remover registros sem texto
df = df.dropna(subset=["text_final"]).copy()
df["genero"] = df["subjects"].fillna("").apply(CatalogoLivros._inferir_genero)

# Modelo de embeddings
modelo = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)

# Usar resumos para representar os livros.
# Caso não existam resumos suficientes, usar uma
# amostra representativa do texto da obra.
textos = df["summary"].fillna("").tolist()

# Gerar vetores
embeddings = modelo.encode(
    textos,
    show_progress_bar=True,
    batch_size=32
)

# Reduzir para três dimensões
reducao = umap.UMAP(
    n_components=3,
    n_neighbors=15,
    min_dist=0.1,
    metric="cosine",
    random_state=42
)

coordenadas = reducao.fit_transform(embeddings)

# Adicionar coordenadas ao DataFrame
df["x"] = coordenadas[:, 0]
df["y"] = coordenadas[:, 1]
df["z"] = coordenadas[:, 2]

# Criar gráfico
fig = px.scatter_3d(
    df,
    x="x",
    y="y",
    z="z",
    color="genero",
    hover_name="title",
    hover_data=["author", "subjects"],
    title="Mapa tridimensional de gêneros literários",
    opacity=0.75
)

fig.update_traces(marker=dict(size=4))

fig.update_layout(
    scene=dict(
        domain=dict(x=[0, 0.78]),
        xaxis_title="Dimensão 1",
        yaxis_title="Dimensão 2",
        zaxis_title="Dimensão 3"
    ),
    legend=dict(
        x=0.8,
        y=1,
        xanchor="left",
        yanchor="top",
        font=dict(size=10),
        tracegroupgap=2
    ),
    margin=dict(l=0, r=10, t=60, b=0),
    height=850
)

Path("static").mkdir(exist_ok=True)
fig.write_html(
    "static/catalogo_3d.html",
    include_plotlyjs=True,
    config={"responsive": True}
)
