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
3. **Criar o ambiente** (Python 3.12 ou mais recente):

   ```bash
   python -m venv .venv
   .venv\Scripts\activate          # Windows
   pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
   pip install -r requirements.txt
   ```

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
| `base_app/` | app base dos professores (secção 16) + `ecac_extractors/` |
| `docs/` | README e notebook dos extratores pré-treinados |

## Correr a app

```bash
cd base_app
python student_pipeline.py      # treina e grava model.joblib
streamlit run app.py
```
