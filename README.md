# ECAC – Projeto (Kiko, André, Zé)

Reconhecimento de emoção em música (quadrantes Q1–Q4) no MERGE Bimodal estragado, com kNN.
Entrega: sábado, 5 dez 2026, 23:59. Plano e divisão de trabalho: ver o doc "ECAC – Plano final do projeto".

## Primeira vez (cada um no seu PC)

1. **Clonar** este repositório (GitHub Desktop: *File → Clone repository*).
2. **Copiar o dataset** para dentro da pasta clonada, com o nome `dataset/`. Fica assim:

   ```text
   ecac-projeto/
     utils.py
     01_primeiro_olhar.ipynb ...
     base_app/
     dataset/            ← a tua cópia (o .gitignore impede que vá para o git)
       build/MERGE_ECAC/...
       dataset/audio/ lyrics/ album_covers/
   ```

   O `utils.py` e a app procuram o dataset neste sítio exato.
3. **Criar o ambiente** (todos com as mesmas versões; cada um instala no seu PC).
   No terminal, dentro da pasta `ecac-projeto`, uma linha de cada vez:

   **Com conda (Anaconda/Miniconda)**:

   ```bash
   conda create -n ecac python=3.12 -y
   conda activate ecac
   python --version                 # tem de dar 3.12.x
   pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
   pip install -r requirements.txt
   ```

   **Sem conda** (Python 3.12 instalado de python.org):

   ```bash
   py -3.12 -m venv .venv
   .venv\Scripts\activate
   pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
   pip install -r requirements.txt
   ```

   No VS Code, nos notebooks: **Select Kernel → Python Environments → ecac** (ou `.venv`).
   Sempre que abrires um terminal para o projeto: `conda activate ecac` primeiro.

## Regras do grupo

1. **Cada um só escreve nos seus ficheiros.** O `utils.py` está congelado.
2. Trabalhamos todos no `main`: **Pull** antes de começar, commits pequenos, **Push** logo a seguir.
3. Nunca editar o notebook de outra pessoa: os notebooks não se fundem bem no git.
4. Sementes fixas (`random_state=0`) em tudo.
5. O teste (`test_songs.csv`) nunca é usado para ajustar nada.

## Ficheiros

| ficheiro | dono |
|---|---|
| `utils.py` | grupo (congelado) |
| `01_primeiro_olhar`, `02_dados`, `04_duplicados`, `05_classes`, `07_08_modelo` | Kiko |
| `03_exploratoria`, `04_media` + `media.py`, `06_avaliacao` + `avaliacao.py` | André |
| `04_faltas_erros`, `04_outliers` + `outliers.py` | Zé |
| `04_06_limpo`, `09_experiencia2`, `12_grelha`, `14_final`, `16_app` | Kiko |
| `10_aprendidas` | André |
| `10_features_ze`, `11_selecao_ze`, `15_interpretacao_ze` | Zé |
| `limpeza.py` (4.6: `aplicar_limpeza()`) | Kiko |
| `preprocessamento.py` (limpeza como passos do Pipeline), `avaliacao_nested.py` (nested CV por artista) | Kiko |
| `duplicados.py` (detetor A2/A3 para a secção 6) | Kiko |
| `matriz_features.py` (matriz de features com o `feature_row` da app), `grelha.py` (secção 12) | Kiko |
| `base_app/passos_pipeline.py` (limpeza 4.3/4.4 dentro do Pipeline da app) | Kiko |
| `base_app/student_pipeline.py` (modelo final da 14), `base_app/hiperparametros.json` (escrito pela 14), `base_app/cache.py` | Kiko |
| `base_app/feat_meta.py`, `base_app/feat_lyrics.py` | Zé |
| `base_app/feat_audio.py` | André |
| `base_app/feat_cover.py` | Zé (`cover_engineered`) e André (`cover_embedding`) |
| `base_app/app.py`, `contract.py`, `ecac_extractors/` | professores (não mexer) |

> ⚠️ `grelha.py`, `avaliacao_nested.py` e `matriz_features.py` são usados pela 11, 12 e 15, e as features de áudio e a cache pela 10.1, 11 e 15: avisar o grupo antes de mexer.

### Como usar o dataset limpo (4.6) nos notebooks

```python
from utils import load_data
from limpeza import aplicar_limpeza, grupos_validacao, COLUNAS_LEAKAGE

meta_train, meta_test, av_train, av_test = load_data()
treino, teste, decisoes = aplicar_limpeza(meta_train, meta_test)   # 904 e 409 linhas
grupos = grupos_validacao(treino)       # para StratifiedGroupKFold (secção 8)
```

### Matriz de features (secções 12 e 14)

`matriz_features.carregar_matriz()` constrói `dataset/features/matriz.csv` da primeira vez (alguns minutos,
usa a cache dos embeddings) e depois só a lê. Se mudarem features ou entrar um embedding novo:
`carregar_matriz(recalcular=True)`.

### Features (secção 10)

Cada um escreve as suas features no seu `base_app/feat_*.py` (o contrato está no topo de cada
ficheiro). Os notebooks e a app usam as mesmas funções, por isso não há duas versões do mesmo código.
| `docs/` | README e notebook dos extratores pré-treinados |

## Correr a app

```bash
cd base_app
python student_pipeline.py      # treina e grava model.joblib
streamlit run app.py
```
