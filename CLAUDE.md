# lad

Classificador de regras baseado em Logical Analysis of Data (LAD), compatível com o scikit-learn.
O algoritmo pode ser ajustado livremente; não precisa seguir o artigo original à risca.

## Fluxo

`CutpointBinarizer` (cortes binários) → `GreedySetCover` (seleção de cortes) → regras:

- **`eager`** (`MaxPatterns`): gera as regras no `fit` e prediz por voto ponderado
- **`lazy`** (`LazyPatterns`): gera a regra no `predict`, para cada instância

## Comandos

```bash
python -m pytest tests
python examples.py
python benchmarks/run.py          # compara antes e depois de mudar o algoritmo
```

Use um ambiente virtual em `.venv` (já ignorado pelo git).

## Regras

- **Refatorar ou otimizar não muda regras, pesos nem predições.** Mudança de resultado só em spec
  que a preveja, com a diferença explicada no Registro
- **Bug se corrige com um teste que falhava antes**
- **Mudança de algoritmo se decide comparando nos mesmos folds**, não por um único split. Diga em
  quantos folds melhorou e piorou
- **As regras precisam continuar legíveis.** Ganho de acurácia que prejudique isso é decisão do
  usuário
- Código, docstrings, commits e README em inglês; specs e conversa em português

## Specs

O trabalho pendente fica em `specs/`; o índice e o status, em `specs/README.md`. Executar com
`/spec <id>`.

**`specs/`, `docs/ideas.md`, `.ideas/`, `.paper/` e `.results/` ficam fora do git**, porque o repositório é
público. Não têm backup nem histórico: nunca adicionar com `git add -f`, e copiar antes de mover ou apagar.

- As marcadas com ⚠️ rodam sozinhas, nunca em sequência
- Nas experimentais (0008, 0010, 0011, 0013, 0014, 0019, 0021 a 0030), quem decide o que vira padrão é o usuário
- A 0000 está autorizada a instalar as dependências que ela lista, dentro do `.venv`

## Git

- Commits só no nome do autor, **sem** linha `Co-Authored-By`
- Mensagem em inglês no padrão Conventional Commits: `tipo(área): verbo no imperativo`, com a área
  opcional. Se vier de uma spec, terminar com `(spec 0000)`. Ex.: `fix(lazy): keep the winning rule`
  - Tipos: `feat`, `fix`, `perf`, `refactor`, `test`, `docs`, `ci`, `chore`
  - Áreas: `infra`, `core`, `eager`, `lazy`, as mesmas das specs
  - Mudança incompatível leva `!` antes dos dois-pontos: `feat(core)!: ...`
- Trabalho em branch própria, criada a partir da `release` e integrada nela
- A `master` só recebe a `release` quando um pacote de mudanças fecha; é aí que sai a tag
- Merge ou push na `master` e na `release`, e criação de tag, só quando o usuário pedir

## Publicar uma versão

1. Na `release`, mudar o `__version__` em `lad/__init__.py`, a citação do `README.md` e o `CITATION.cff`
2. Conferir o relatório da `release` na aba Actions
3. Integrar a `release` na `master`. O GitHub roda os testes e cria a tag `vX.Y.Z`. Versão menor que a última tag é
   recusada
4. Depois da tag, apagar as linhas do `benchmarks/expected_changes.md` na `release`
