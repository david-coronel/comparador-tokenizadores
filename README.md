# 🔤 Comparador de Tokenizadores

Sistema para contar y comparar tokens de textos usando tokenizadores reales de grandes modelos (OpenAI, Meta LLaMA, HuggingFace) y estrategias clásicas locales.

## 🚀 Demo Web

Abre `index.html` en tu navegador (o servilo con cualquier servidor estático):

```bash
python3 -m http.server 8080
# http://localhost:8080/index.html
```

### Familias soportadas en la web
- **🟢 OpenAI** — GPT-4o, GPT-4, GPT-3, GPT-2 (via `gpt-tokenizer`, exacto al 100%)
- **🟣 Meta LLaMA** — LLaMA 2, LLaMA 3 / 3.1 (via `llama-tokenizer-js`)
- **🟡 HuggingFace** — GPT-2, BERT, RoBERTa, T5, Mistral (via `@xenova/transformers`)
- **🟠 Locales** — Palabras, Caracteres, Oraciones, Espacios, Subword simulado, GPT regex

## 🐍 Script Python (textos largos)

Para procesar textos masivos sin colgar el navegador (ej. la Biblia completa):

```bash
# Tokenizador único
python3 contar_tokens.py texto.txt -f openai -m gpt-4o

# Modo comparativo: todos los tokenizadores
python3 contar_tokens.py texto.txt --all --html reporte.html

# Solo OpenAI + locales (más rápido)
python3 contar_tokens.py texto.txt --all --families openai,local

# Salidas
python3 contar_tokens.py texto.txt --all --json resultado.json --html viz.html
```

### Requisitos Python
```bash
pip install tiktoken transformers sentencepiece
```

### Benchmark real
Texto de **180.000 caracteres** (50.001 tokens):

| Tokenizador | Tiempo |
|---|---|
| OpenAI (tiktoken) | ~90-450ms |
| HuggingFace | ~250-500ms |
| Locales | ~1-20ms |
| LLaMA | ~600-2300ms |

## 📊 Reporte comparativo

El modo `--all` genera una tabla comparativa + HTML interactivo con visualización de tokens por modelo.

```
═══════════════════════════════════════════════════════════════════════
                       📊 RESULTADOS COMPARATIVOS
═══════════════════════════════════════════════════════════════════════
Tokenizador                     Tokens      Chars   Palabras   Tiempo
───────────────────────────────────────────────────────────────────────
openai/gpt-4o                   12,001     51,001     10,000    457ms
openai/gpt-4                    12,001     51,001     10,000    167ms
llama/llama3                    12,001     51,001     10,000    629ms
hf/Xenova/bert-base-uncased       15,000     51,001     10,000    363ms
...
```

## 🛡️ Privacidad

Ningún tokenizador le pega a una API externa para procesar tu texto. Todo corre localmente:
- **OpenAI**: se descarga el vocabulario BPE (~1-2MB) una sola vez.
- **HuggingFace**: se descarga `tokenizer.json` una sola vez por modelo.
- **LLaMA / Locales**: 100% offline.

## 📁 Estructura

```
.
├── index.html           # App web interactiva
├── contar_tokens.py     # Script CLI para textos largos
└── README.md
```

## 📝 Licencia

MIT
