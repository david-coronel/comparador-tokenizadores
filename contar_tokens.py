#!/usr/bin/env python3
"""
Tokenizador de textos largos con soporte para OpenAI, HuggingFace, Meta LLaMA y algoritmos locales.
Modo --all: corre todos los tokenizadores y genera reporte comparativo.
"""

import argparse
import json
import sys
import time
import re
import html as html_module
from pathlib import Path
from collections import Counter

# ---------------------------------------------------------------------------
# Tokenizers
# ---------------------------------------------------------------------------

OPENAI_MODELS = {
    'gpt-4o': 'o200k_base',
    'gpt-4': 'cl100k_base',
    'gpt-3': 'p50k_base',
    'gpt-2': 'r50k_base',
}

LLAMA_MODELS = {
    'llama2': 'NousResearch/Llama-2-7b-hf',
    'llama3': 'NousResearch/Meta-Llama-3-8B',
}

HF_MODELS = {
    'gpt2': 'Xenova/gpt2',
    'bert': 'Xenova/bert-base-uncased',
    'roberta': 'Xenova/roberta-base',
    't5': 'Xenova/t5-small',
    'mistral': 'mistralai/Mistral-7B-Instruct-v0.2',
}

LOCAL_MODELS = ['word', 'char', 'sentence', 'whitespace', 'subword', 'gpt-regex']

_cache = {}


def get_openai_encoder(model: str):
    import tiktoken
    name = OPENAI_MODELS[model]
    if name not in _cache:
        _cache[name] = tiktoken.get_encoding(name)
    return _cache[name]


def get_hf_tokenizer(model_id: str):
    from transformers import AutoTokenizer
    if model_id not in _cache:
        _cache[model_id] = AutoTokenizer.from_pretrained(model_id)
    return _cache[model_id]


def tokenize_openai(text: str, model: str):
    enc = get_openai_encoder(model)
    ids = enc.encode(text)
    return [{"id": tid, "text": _safe_decode(enc, [tid])} for tid in ids]


def tokenize_hf(text: str, model_id: str):
    tok = get_hf_tokenizer(model_id)
    out = tok(text, return_tensors=None, add_special_tokens=False)
    ids = out['input_ids']
    return [{"id": tid, "text": tok.decode([tid], skip_special_tokens=False)} for tid in ids]


def tokenize_llama(text: str, model: str):
    hf_id = LLAMA_MODELS[model]
    tok = get_hf_tokenizer(hf_id)
    out = tok(text, return_tensors=None, add_special_tokens=False)
    ids = out['input_ids']
    return [{"id": tid, "text": tok.decode([tid], skip_special_tokens=False)} for tid in ids]


def _safe_decode(enc, token_ids):
    try:
        return enc.decode(token_ids)
    except Exception:
        return '\ufffd'


def tokenize_local(text: str, strategy: str):
    if strategy == 'word':
        return [{"id": None, "text": t} for t in re.findall(r'\w+|[^\w\s]|\n', text)]
    elif strategy == 'char':
        return [{"id": None, "text": c} for c in text]
    elif strategy == 'sentence':
        parts = re.split(r'(?<=[.!?])(?=\s+|$)', text)
        return [{"id": None, "text": s.strip()} for s in parts if s.strip()]
    elif strategy == 'whitespace':
        return [{"id": None, "text": t} for t in text.split() if t]
    elif strategy == 'subword':
        words = text.split()
        tokens = []
        prefixes = ['un', 're', 'in', 'des', 'pre', 'sub', 'co', 'multi', 'anti', 'over']
        suffixes = ['ing', 'ed', 'er', 'tion', 'sion', 'able', 'ible', 'mente', 'ción', 'dad']
        for word in words:
            w = word
            for pref in prefixes:
                if len(w) > len(pref) + 3 and w.lower().startswith(pref):
                    tokens.append({"id": None, "text": w[:len(pref)]})
                    w = w[len(pref):]
                    break
            suffixed = False
            for suff in suffixes:
                if len(w) > len(suff) + 3 and w.lower().endswith(suff):
                    tokens.append({"id": None, "text": w[:-len(suff)]})
                    tokens.append({"id": None, "text": w[-len(suff):]})
                    w = ''
                    suffixed = True
                    break
            if not suffixed and w:
                if len(w) > 8:
                    mid = len(w) // 2
                    tokens.append({"id": None, "text": w[:mid]})
                    tokens.append({"id": None, "text": w[mid:]})
                else:
                    tokens.append({"id": None, "text": w})
        return tokens
    elif strategy == 'gpt-regex':
        return [{"id": None, "text": t} for t in re.findall(r"'(?:[sdmt]|re|ve|ll)|\w+|\d+\.?\d*|[^\w\s\d]|\n", text)]
    else:
        raise ValueError(f"Estrategia local desconocida: {strategy}")


# ---------------------------------------------------------------------------
# Stats
# ---------------------------------------------------------------------------

def compute_stats(text: str, tokens: list):
    unique_ids = set()
    for t in tokens:
        if t['id'] is not None:
            unique_ids.add(t['id'])
            if len(unique_ids) > 1_000_000:
                break
    return {
        'tokens': len(tokens),
        'chars': len(text),
        'words': len(text.split()) if text.strip() else 0,
        'unique': len(unique_ids),
    }


# ---------------------------------------------------------------------------
# Reportes
# ---------------------------------------------------------------------------

def print_table(results: list):
    """Imprime tabla comparativa en consola."""
    print()
    print("═" * 80)
    print("📊 RESULTADOS COMPARATIVOS".center(80))
    print("═" * 80)
    header = f"{'Tokenizador':<25} {'Tokens':>12} {'Chars':>10} {'Palabras':>10} {'Únicos':>10} {'Tiempo':>8}"
    print(header)
    print("─" * 80)
    for r in results:
        line = f"{r['name']:<25} {r['stats']['tokens']:>12,} {r['stats']['chars']:>10,} {r['stats']['words']:>10,} {r['stats']['unique']:>10,} {r['time_ms']:>7.0f}ms"
        print(line)
    print("═" * 80)
    print()


def generate_html(results: list, text: str, max_display: int = 3000):
    """Genera HTML comparativo con todos los tokenizadores."""
    # CSS
    css = """
    :root { --bg:#0b1020; --surface:#141b2d; --surface-light:#1e2740; --text:#e2e8f0; --text-muted:#94a3b8; --accent:#38bdf8; --success:#4ade80; --warning:#fbbf24; --danger:#f87171; --purple:#c084fc; }
    body { font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, Helvetica, Arial, sans-serif; background: var(--bg); color: var(--text); margin:0; padding:2rem 1rem; }
    .container { max-width:1400px; margin:0 auto; }
    h1 { font-size:1.8rem; background: linear-gradient(135deg, var(--accent), var(--success)); -webkit-background-clip:text; -webkit-text-fill-color:transparent; }
    table { width:100%; border-collapse:collapse; margin:1.5rem 0; font-size:0.95rem; }
    th, td { padding:0.6rem 0.8rem; text-align:right; border-bottom:1px solid var(--surface-light); }
    th { text-align:left; color: var(--text-muted); font-weight:600; text-transform:uppercase; font-size:0.75rem; letter-spacing:0.05em; }
    td:first-child, th:first-child { text-align:left; }
    tr:hover td { background: rgba(255,255,255,0.02); }
    .tokens { background: var(--surface); border:1px solid var(--surface-light); border-radius:0.5rem; padding:0.75rem; display:flex; flex-wrap:wrap; gap:0.35rem; font-family: 'Fira Code', ui-monospace, Menlo, Monaco, Consolas, monospace; font-size:0.8rem; line-height:1.5; max-height:350px; overflow-y:auto; }
    .token { display:inline-flex; align-items:center; gap:0.25rem; padding:0.2rem 0.4rem; border-radius:0.3rem; background:rgba(56,189,248,0.08); border:1px solid rgba(56,189,248,0.2); }
    .token .index { font-size:0.6rem; color: var(--text-muted); background:rgba(255,255,255,0.06); padding:0.05rem 0.15rem; border-radius:0.15rem; }
    .token .id { font-size:0.6rem; color: var(--warning); font-weight:700; }
    .truncated { width:100%; text-align:center; padding:0.5rem; color: var(--warning); font-style:italic; font-size:0.8rem; }
    .section { margin:2rem 0; }
    .section h2 { font-size:1.1rem; color: var(--accent); margin-bottom:0.5rem; }
    .meta { color: var(--text-muted); font-size:0.85rem; margin-bottom:0.75rem; }
    code { background:rgba(255,255,255,0.06); padding:0.1rem 0.3rem; border-radius:0.25rem; font-family: 'Fira Code', monospace; font-size:0.8rem; }
    .best { color: var(--success); font-weight:700; }
    .worst { color: var(--danger); font-weight:700; }
    """

    # Tabla comparativa
    rows = []
    # Encontrar min/max para resaltar
    token_counts = [r['stats']['tokens'] for r in results]
    min_tok, max_tok = min(token_counts), max(token_counts)

    for r in results:
        tok = r['stats']['tokens']
        tok_cls = 'best' if tok == min_tok else ('worst' if tok == max_tok else '')
        rows.append(f"""
        <tr>
            <td><strong>{html_module.escape(r['name'])}</strong></td>
            <td class="{tok_cls}">{tok:,}</td>
            <td>{r['stats']['chars']:,}</td>
            <td>{r['stats']['words']:,}</td>
            <td>{r['stats']['unique']:,}</td>
            <td>{r['time_ms']:.0f}ms</td>
        </tr>
        """)

    table_html = f"""
    <table>
        <thead>
            <tr><th>Tokenizador</th><th>Tokens</th><th>Chars</th><th>Palabras</th><th>Únicos</th><th>Tiempo</th></tr>
        </thead>
        <tbody>
            {''.join(rows)}
        </tbody>
    </table>
    """

    # Secciones de tokens
    sections = []
    for r in results:
        tokens = r['tokens'][:max_display]
        remaining = len(r['tokens']) - max_display
        parts = []
        for i, tok in enumerate(tokens):
            idx = f'<span class="index">{i}</span>'
            id_badge = f'<span class="id">#{tok["id"]}</span>' if tok["id"] is not None else ''
            safe = html_module.escape(tok["text"])
            if tok["text"] == '\n':
                safe = '<span style="color:#fbbf24">↵</span>'
            elif not tok["text"]:
                safe = '<span style="opacity:0.5">␣</span>'
            parts.append(f'<span class="token">{idx}{id_badge}{safe}</span>')
        tokens_html = '\n'.join(parts)
        if remaining > 0:
            tokens_html += f'\n<div class="truncated">... y {remaining:,} tokens más no mostrados</div>'

        first_five = ', '.join(
            '↵' if t['text'] == '\n' else html_module.escape(t['text'])
            for t in r['tokens'][:5]
        )

        sections.append(f"""
        <div class="section">
            <h2>🔹 {html_module.escape(r['name'])} — {r['stats']['tokens']:,} tokens</h2>
            <p class="meta">Primeros tokens: <code>{first_five}</code></p>
            <div class="tokens">
                {tokens_html}
            </div>
        </div>
        """)

    return f"""<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="UTF-8">
<title>Comparación de Tokenizadores</title>
<style>{css}</style>
</head>
<body>
<div class="container">
<h1>🔤 Comparación de Tokenizadores</h1>
<p class="meta">Texto: {len(text):,} caracteres | {len(text.split()):,} palabras</p>
{table_html}
{''.join(sections)}
</div>
</body>
</html>"""


# ---------------------------------------------------------------------------
# Runners
# ---------------------------------------------------------------------------

def run_single(text, family, model):
    t0 = time.time()
    if family == 'openai':
        tokens = tokenize_openai(text, model)
    elif family == 'llama':
        tokens = tokenize_llama(text, model)
    elif family == 'hf':
        tokens = tokenize_hf(text, model)
    else:
        tokens = tokenize_local(text, model)
    elapsed = (time.time() - t0) * 1000
    stats = compute_stats(text, tokens)
    return {
        'name': f'{family}/{model}',
        'family': family,
        'model': model,
        'tokens': tokens,
        'stats': stats,
        'time_ms': elapsed,
    }


def run_all(text, allowed_families=None):
    if allowed_families is None:
        allowed_families = {'openai', 'llama', 'hf', 'local'}
    runners = []
    # OpenAI
    if 'openai' in allowed_families:
        for m in OPENAI_MODELS:
            runners.append(('openai', m))
    # LLaMA
    if 'llama' in allowed_families:
        for m in LLAMA_MODELS:
            runners.append(('llama', m))
    # HF
    if 'hf' in allowed_families:
        for m in HF_MODELS:
            runners.append(('hf', HF_MODELS[m]))
    # Local
    if 'local' in allowed_families:
        for m in LOCAL_MODELS:
            runners.append(('local', m))

    results = []
    total = len(runners)
    for i, (family, model) in enumerate(runners, 1):
        label = f'{family}/{model}'
        print(f'  [{i}/{total}] ⚙️  {label} ...', end=' ', flush=True)
        try:
            res = run_single(text, family, model)
            results.append(res)
            print(f"✅ {res['stats']['tokens']:,} tokens en {res['time_ms']:.0f}ms")
        except Exception as e:
            print(f'❌ Error: {e}')
    return results


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description='Tokenizador de textos largos. Soporta OpenAI (tiktoken), HuggingFace (transformers), Meta LLaMA y algoritmos locales.'
    )
    parser.add_argument('input', nargs='?', help='Archivo de texto (default: stdin)')
    parser.add_argument('-f', '--family', choices=['openai', 'hf', 'llama', 'local'], default=None,
                        help='Familia de tokenizador (default: --all si no se especifica)')
    parser.add_argument('-m', '--model', default=None,
                        help='Modelo o estrategia')
    parser.add_argument('--all', action='store_true',
                        help='Correr TODOS los tokenizadores y generar reporte comparativo')
    parser.add_argument('--families', default=None,
                        help='Familias a incluir en modo --all (ej: openai,local). Por defecto: todas')
    parser.add_argument('--json', metavar='FILE', help='Guardar resultado como JSON')
    parser.add_argument('--html', metavar='FILE', help='Generar visualización HTML')
    parser.add_argument('--max-display', type=int, default=3000, help='Máximo de tokens a visualizar en HTML (default: 3000)')
    args = parser.parse_args()

    # Leer entrada
    if args.input:
        text = Path(args.input).read_text(encoding='utf-8')
    else:
        text = sys.stdin.read()

    if not text.strip():
        print('Error: el texto está vacío.', file=sys.stderr)
        sys.exit(1)

    print(f'📄 Texto leído: {len(text):,} caracteres | {len(text.split()):,} palabras')

    # Determinar modo
    if args.all or (args.family is None and args.model is None):
        # Filtrar familias si se especificaron
        allowed_families = set()
        if args.families:
            allowed_families = {f.strip().lower() for f in args.families.split(',')}
        else:
            allowed_families = {'openai', 'llama', 'hf', 'local'}
        print(f'\n🚀 Modo comparativo: familias={allowed_families}\n')
        results = run_all(text, allowed_families)
        print_table(results)

        if args.json:
            payload = {
                'text_chars': len(text),
                'text_words': len(text.split()),
                'results': [
                    {'name': r['name'], 'stats': r['stats'], 'time_ms': r['time_ms']}
                    for r in results
                ]
            }
            with open(args.json, 'w', encoding='utf-8') as f:
                json.dump(payload, f, ensure_ascii=False, indent=2)
            print(f'💾 JSON guardado: {args.json}')

        if args.html:
            html_out = generate_html(results, text, args.max_display)
            with open(args.html, 'w', encoding='utf-8') as f:
                f.write(html_out)
            print(f'🌐 HTML comparativo guardado: {args.html}')
    else:
        if args.family is None:
            args.family = 'openai'
        if args.model is None:
            args.model = 'gpt-4o'

        print(f'⚙️  Tokenizando con {args.family}/{args.model}...')
        res = run_single(text, args.family, args.model)
        print(f"✅ Listo en {res['time_ms']:.0f}ms")
        print(f"   Tokens: {res['stats']['tokens']:,} | Caracteres: {res['stats']['chars']:,} | Palabras: {res['stats']['words']:,} | Únicos: {res['stats']['unique']:,}")

        if args.json:
            with open(args.json, 'w', encoding='utf-8') as f:
                json.dump({'stats': res['stats'], 'tokens': res['tokens']}, f, ensure_ascii=False, indent=None)
            print(f'💾 JSON guardado: {args.json}')

        if args.html:
            html_out = generate_html([res], text, args.max_display)
            with open(args.html, 'w', encoding='utf-8') as f:
                f.write(html_out)
            print(f'🌐 HTML guardado: {args.html}')


if __name__ == '__main__':
    main()
