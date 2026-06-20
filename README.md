# FTS Memory MCP

Um sistema de memória de longo prazo baseado em [SQLite FTS5](https://www.sqlite.org/fts5.html) (Full-Text Search) para agentes de IA, exposto como um servidor [Model Context Protocol (MCP)](https://modelcontextprotocol.io).

> Não é um grafo. Não é RAG. Uma arquitetura genuinamente distinta onde o conhecimento é armazenado como texto indexado por FTS5 com ranking BM25, e a recuperação funciona por **busca textual otimizada** — não busca de texto ingênua ou travessia de nós.

## O Que Ele Faz

Quando um agente de IA (Cursor, Claude Desktop, Windsurf, Cline, etc.) esquece tudo entre sessões, o FTS Memory persiste fatos estruturados como texto indexado. O agente pode então recuperar contexto relevante consultando com linguagem natural — tudo em tempo real, offline, sem nenhuma chamada de API externa.

## Recursos

- **Busca Full-Text com FTS5** — Recupere fatos armazenados usando busca textual otimizada com ranking BM25
- **Scoring Híbrido** — Combina relevância FTS5 (BM25), reforço hebbiano (magnitude) e frescor temporal (recência)
- **Zero Dependências Pesadas** — Todo o cálculo é puramente SQLite. Executa offline com endpoint LLM opcional para destilação de fatos
- **Linguagem Agnóstica** — Funciona com textos Unicode: Português, Chinês, Japonês, Árabe etc. Sem lógica específica para inglês
- **Multi-Região (Namespace)** — Separe memórias por projeto usando regiões, com detecção automática via env var, config file ou basename do diretório de trabalho

## Início Rápido

```bash
# Instale o pacote (inclui dependências)
pip install -e .

# Verifique se a CLI funciona
python3 -m fts_mem.server.cli stats
```

> **Nota:** As dependências `numpy` (código vetorial legado) e `pydantic` (destilação LLM) são importadas em tempo de execução mas não declaradas em `pyproject.toml`. Se precisar dos módulos legados, instale-as separadamente.

### Uso da CLI

```bash
# Lembrar/armazenar um fato (opcional --type para rotular fatos)
python3 -m fts_mem.server.cli remember "Redis serve como cache de sessão" --type arquitetura

# Recuperar fatos semanticamente similares
python3 -m fts_mem.server.cli recall "estratégia de caching de sessão" -k 3

# Listar todos os fatos armazenados com metadados
python3 -m fts_mem.server.cli list

# Aplicar curva temporal de esquecimento para remover memórias obsoletas / sem uso
python3 -m fts_mem.server.cli decay

# Visualizar estatísticas atuais da memória (dimensão, quantidade de regiões, contagem de fatos)
python3 -m fts_mem.server.cli stats

# Destilar texto bruto em fatos estruturados via LLM
python3 -m fts_mem.server.cli distill "Texto longo para extrair informações"
```

Também pode usar o console script (instalado automaticamente):

```bash
fts-mem remember "Fato a armazenar" --type categoria --region meu_projeto
fts-mem recall "consulta aqui" -k 5
```

## Integração com Servidor MCP

O FTS Memory expõe **9 ferramentas** ao executar como um servidor MCP:

| Ferramenta | Parâmetros | Descrição |
|-----------|------------|-----------|
| `remember`   | `content`, `fact_type?`, `region?`, `use_distiller?` | Armazenar um fato na memória FTS (com deduplicação SHA256) |
| `recall`     | `query`, `top_k=3`, `region?` | Recuperar fatos similares via FTS5 full-text search com scoring híbrido |
| `forget`     | `glyph_id` | Deletar um fato específico da memória |
| `decay`      | `decay_rate=0.05`, `threshold=0.15` | Aplicar curva temporal de esquecimento (remover fatos com magnitude baixa) |
| `stats`      | — | Estatísticas da memória (dimensões, regiões, glyphs, fatos) |
| `list_facts` | `region?`, `max_items=50` | Listar todos os fatos armazenados com metadados |
| `distill`    | `text`, `use_distiller?`, `fact_type?` | Destilar texto em fatos estruturados via LLM |
| `list_regions` | — | Listar todas as regiões (namespaces) que contêm fatos |
| `current_region` | — | Mostrar a região auto-detectada atual e sua fonte (env var, config file, ou cwd) |

### Cursor (`~/.cursor/settings.json`)

```json
{
  "mcpServers": {
    "fts-mem": {
      "command": "python3",
      "args": ["-m", "fts_mem.server.mcp_server"],
      "env": {
        "FTS_MEM_DB": "/home/user/.fts_mem.db"
      }
    }
  }
}
```

### Claude Desktop / Cline (`claude_desktop_config.json`)

```json
{
  "mcpServers": {
    "fts-memory": {
      "command": "python3",
      "args": ["-m", "fts_mem.server.mcp_server"],
      "env": {
        "FTS_MEM_DB": "/home/user/.fts_mem.db"
      }
    }
  }
}
```

### Windsurf (`~/.windsurf/servers/mcp.json`)

Crie as pastas se elas não existirem antes de criar o mcp.json:
```bash
mkdir -p ~/.windsurf/servers && touch ~/.windsurf/servers/mcp.json
```

Em seguida, adicione este conteúdo ao `mcp.json`:

```json
{
  "$schema": "https://raw.githubusercontent.com/BuilderIO/windsurf/main/schemas/mcp_config_schema.json",
  "servers": {
    "fts-mem": {
      "command": "python3",
      "args": ["-m", "fts_mem.server.mcp_server"],
      "env": {
        "FTS_MEM_DB": "/home/user/.fts_mem.db"
      }
    }
  }
}
```

### OpenCode (`~/.config/opencode/opencode.json`)

Adicione um servidor MCP local no seu `opencode.json`:

```json
{
  "mcp": {
    "fts-memory": {
      "type": "local",
      "command": ["python3", "-m", "fts_mem.server.mcp_server"],
      "environment": {
        "FTS_MEM_DB": "/home/user/.fts_mem.db"
      },
      "enabled": true
    }
  }
}
```

Após configurar, você pode usar as ferramentas diretamente nas suas conversas:

- `use the fts-memory tools to remember that Python uses pytest for testing`
- `recall facts about caching strategies using recall`
- List all stored facts or check memory stats with `stats`

> **Dica:** Para habilitar ou desabilitar ferramentas do MCP no opencode.json:
> ```json
> {
>   "tools": {
>     "fts-memory_*": true
>   }
> }
> ```

## Configuração

### Variáveis de Ambiente

| Variável | Padrão | Descrição |
|----------|--------|-----------|
| `FTS_MEM_DB` | `~/.fts_mem.db` (MCP/CLI) / `~/.fts_mem/memory.db` (MemoryConfig API) | Caminho do banco de dados SQLite para armazenamento |
| `HOLO_MEM_DB` | — | Alias legado para `FTS_MEM_DB` |
| `FTS_MEM_MAX_CONTENT` | `8192` | Máx. de caracteres por fato (evita consumo excessivo de RAM) |
| `HOLO_MEM_MAX_CONTENT` | — | Alias legado para `FTS_MEM_MAX_CONTENT` |
| `FTS_MEM_DIMENSIONS`  | `1024` | Dimensionalidade do espaço vetorial (mantido para compatibilidade de API, não usado pelo path FTS5) |
| `FTS_MEM_REGION`      | — | Força o nome da região (namespace de projeto) |
| `HOLO_MEM_REGION`     | — | Alias legado para `FTS_MEM_REGION` |
| `OPENAI_BASE_URL`      | — | URL base para LLM (destilação opcional) |
| `FTS_MEM_OPENAI_BASE_URL` | — | Alias alternativo para `OPENAI_BASE_URL` |
| `HOLO_MEM_OPENAI_BASE_URL` | — | Alias legado para `OPENAI_BASE_URL` |
| `OPENAI_API_KEY`       | — | Key de API para LLM (destilação opcional) |
| `FTS_MEM_OPENAI_API_KEY` | — | Alias alternativo para `OPENAI_API_KEY` |
| `HOLO_MEM_OPENAI_API_KEY` | — | Alias legado para `OPENAI_API_KEY` |
| `OPENAI_MODEL`         | `gpt-4o-mini` | Modelo LLM para destilação |
| `FTS_MEM_OPENAI_MODEL` | — | Alias alternativo para `OPENAI_MODEL` |

> **Nota:** As variáveis `HOLO_MEM_*` ainda são aceitas como alias legados para compatibilidade com versões anteriores.

### Detecção de Região

A região (namespace de projeto) é resolvida na seguinte ordem:

1. Variável de ambiente `FTS_MEM_REGION` (ou `HOLO_MEM_REGION`)
2. Arquivo `.fts_mem/config.json` (procurado a partir do cwd para cima)
3. Nome basename do diretório de trabalho atual
4. `"default"` (fallback)

### Aprimamento Opcional com LLM

Quando `OPENAI_API_KEY` (ou `FTS_MEM_OPENAI_API_KEY`) estiver definido, o servidor pode opcionalmente resumir e extrair informações do texto de entrada bruto antes de armazenar. Isso produz fatos mais limpos e estruturados, mas requer um backend compatível com OpenAI rodando (OpenRouter, Together.ai, Anyscale etc).

## Como Funciona (Por Dentro)

1. **Armazenamento** — Cada fato é armazenado como texto em um banco SQLite com uma tabela FTS5 (Full-Text Search) para indexação. A tabela `facts` contém o conteúdo bruto e metadados; a tabela `facts_fts` mantém o índice de busca sincronizado via triggers. Deduplicação é feita via SHA256 hash do conteúdo.

2. **Busca FTS5** — Consultas são convertidas em expressões `MATCH` do FTS5 com prefix matching (ex: `"session"` vira `"session*"` para encontrar "sessions"). Frases entre aspas são mantidas intactas para correspondência exata. Termos são unidos com `OR` (não `AND`).

3. **Scoring Híbrido** — A pontuação final combina três sinais:
    - **BM25 rank** do FTS5 (relevância textual)
    - **Magnitude hebbiana** (fatos acessados frequentemente ganham boost via `reinforce()`)
    - **Bônus de recência** (`log(hours_since + e) * 0.3`, log-scaled baseado em horas desde o último acesso)

4. **Fallback de Região** — Se uma busca scoped por região não retornar resultados, o sistema automaticamente procura em todas as regiões.

## Estrutura do Projeto

```
holographic-memory/
├── fts_mem/                 # Pacote principal
│   ├── __init__.py          # Lazy-import proxy (exporta 7 nomes públicos)
│   ├── core/                # Primitivos vetoriais legados (compatibilidade)
│   │   ├── encoder.py       # Texto → hipervetor (SHA256 slot vectors)
│   │   ├── binding.py       # FFT bind/unbind via convolução circular
│   │   ├── operations.py    # normalize, superposition, dot_product
│   │   └── config.py        # MemoryConfig, env vars, region detection
│   ├── memory/              # Persistência + orquestração
│   │   ├── storage.py       # Camada SQLite + FTS5 virtual table + triggers
│   │   ├── orchestrator.py  # API FTSMemory: remember/recall/forget/decay
│   │   └── migrate.py       # Script de migração legado → FTS5
│   ├── distiller.py         # Extração de conhecimento via LLM (Pydantic JSON schema)
│   ├── plasticity/          # Aprendizado hebbiano e curvas de decaimento temporal
│   │   └── reinforcement.py # reinforce(), decay(), should_prune()
│   └── server/              # Superfície de ferramentas MCP + CLI
│       ├── mcp_server.py    # FastMCP: 9 tools (remember, recall, forget...)
│       └── cli.py           # python3 -m fts_mem.server.cli <command>
│
├── tests/                   # Testes unitários (unittest)
│   └── test_fts.py          # 407 linhas, 9 classes de teste
│
├── pyproject.toml           # Dependências + setuptools entry point
└── README.md
```

### Executando Testes

```bash
python3 -m pytest tests/
python3 -m pytest --cov=fts_mem tests/   # com cobertura de código
```

## Migração de Holographic Memory → FTS

Se você está migrando de uma instalação anterior do Holographic Memory (baseado em vetores hipervetoriais):

```bash
# Migrar dados do DB legado para o novo DB FTS5
python -m fts_mem.memory.migrate \
    --old ~/.holo_mem.db \
    --new ~/.fts_mem_fts.db

# Depois, atualize HOLO_MEM_DB → FTS_MEM_DB nas suas configurações de MCP
```

A migração copia todos os fatos, glyphs e regiões para o novo schema FTS5. Dados vetoriais BLOB do DB legado são ignorados (não aplicáveis ao novo sistema).

## Licença

MIT — livre para uso, modificação e distribuição.
