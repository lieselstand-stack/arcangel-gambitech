# Launcher gráfico do ArcAngel Gambitech

`launcher_gambitech.py` é o launcher gráfico em PySide6 para iniciar, parar e configurar o servidor do `arcangel-gambitech`. Ele suporta as três famílias de modelos:

- **Inkling 2 Mini** (`inkling2_loop` e demais arquiteturas não mapeadas)
- **Qwen4 35B A3B** (`qwen4exp`)
- **Mistral 5 Nano 95B A7B** (`nemochonk`)

O launcher detecta automaticamente placa, modelo, `mmproj`, helper de visão, assets, servidor e biblioteca, mas não instala nem compila dependências. Ele precisa ficar na **raiz do repositório**, pois resolve os caminhos relativos a partir da própria pasta (`server/`, `build/`, `profiles/`, `cards.tsv`).

## Ícone

A interface usa `icons/launcher.png` como ícone da janela/aplicativo e como logo no cabeçalho.

## Requisitos

- Python 3 com **PySide6** instalado no Python usado para abrir o launcher.
- Repositório com:
  - `cards.tsv`
  - `server/run.sh`
  - `server/.venv/bin/python`
  - `build/libinkling.so`
  - `profiles/nano-q4.routes` (para o Mistral 5)
- Modelo GGUF compatível com a família escolhida/detectada.
- Para Qwen4 com imagens: `mmproj-F16.gguf` (ou outro `mmproj*.gguf`) e helper `ink-vision`.
- Para Inkling: assets com `tokenizer.json` e `chat_template.jinja`.

Sem `sudo` para executar o launcher. Se o PySide6 não estiver disponível no sistema, instale em um ambiente virtual ou no usuário:

```bash
python3 -m venv .venv-launcher
.venv-launcher/bin/pip install PySide6
.venv-launcher/bin/python launcher_gambitech.py
```

## Execução

Na raiz do repositório:

```bash
python3 launcher_gambitech.py
```

Para imprimir o `run.env` que seria gerado, sem abrir a interface:

```bash
python3 launcher_gambitech.py --print-env
```

O `--print-env` carrega `launcher.json` se existir, completa os dados com a detecção automática e mostra o resultado no terminal.

## Arquivos de configuração

O launcher usa configuração própria e não lê nem altera `~/.config/arcangel/arcangel.env` nem o `.env` do repositório.

| Arquivo | Conteúdo |
|---|---|
| `~/.config/arcangel-gambitech/launcher.json` | Estado da interface: família, placa, modelo, `mmproj`, perfil de quantização, sliders, opções e idioma. |
| `~/.config/arcangel-gambitech/run.env` | Ambiente gerado a cada início do servidor e passado ao `server/run.sh` via `ARCANGEL_CONFIG`. |

O diretório base respeita `XDG_CONFIG_HOME`; por padrão é `~/.config`.

A configuração existente é preservada. Ao abrir:

- um modelo válido já salvo é mantido;
- placa, modelo, `mmproj` ausentes ou inválidos são preenchidos pela detecção;
- ao iniciar, o `launcher.json` é salvo novamente;
- o botão **Resetar** restaura os padrões, mantendo o idioma e um modelo/placa válidos quando disponíveis.

## Detecção automática

### Placa

Ordem de detecção:

1. variável `ARCANGEL_CARD`;
2. `lspci -nn`;
3. `/sys/bus/pci/devices`.

Os IDs e padrões de placa vêm de `cards.tsv`. A placa detectada aparece no grupo **Ambiente** e pode ser trocada manualmente no combo. Se nenhuma placa for detectada, o campo fica vazio e `ARCANGEL_CARD` não é exportado.

### Modelos GGUF

Pastas e variáveis consultadas:

- `ARCANGEL_MODEL` (arquivo específico);
- `ARCANGEL_MODEL_DIRS` (lista separada por `:`);
- `ARCANGEL_MODEL_DIR` e `ARCANGEL_MODELS_DIR`;
- `$XDG_DATA_HOME/arcangel/models` (padrão `~/.local/share/arcangel/models`);
- `models/` na raiz do repositório;
- `models/` na pasta pai do repositório;
- `models/` no diretório atual;
- `/models`.

A busca ignora `mmproj*.gguf` e shards secundários (`-00002-of-00002.gguf`, etc.). Para modelos divididos em shards, selecione o **primeiro shard**. O `mmproj` é pareado automaticamente na mesma pasta do modelo, dando preferência a `mmproj-F16.gguf`.

O botão **Escolher...** abre o seletor de arquivos. O botão **Detectar caminhos** refaz a detecção e, se o modelo atual estiver vazio ou inválido, preenche o primeiro modelo encontrado e seu `mmproj`.

### Helper de visão

O helper `ink-vision` é procurado em:

- `ARCANGEL_VISION_HELPER`;
- `build/ink-vision` no repositório;
- `../arcangel-vision/build/ink-vision`;
- `../../arcangel-vision/build/ink-vision`;
- `~/arcangel-vision/build/ink-vision`;
- `~/.local/bin/ink-vision`;
- `PATH` (`shutil.which("ink-vision")`).

Ele só é obrigatório para Qwen4 com `mmproj` preenchido.

### Assets do Inkling

A pasta de assets deve conter `tokenizer.json` e `chat_template.jinja`. Locais procurados:

- `ARCANGEL_ASSETS`;
- `$XDG_DATA_HOME/arcangel/assets`;
- `assets/` na raiz do repositório;
- `server/` na raiz do repositório.

### Runtime

- `server/run.sh` precisa existir;
- `build/libinkling.so` precisa existir;
- `server/.venv/bin/python` precisa ser executável.

O grupo **Ambiente** mostra um resumo (`lib`, `servidor`, `helper`, `assets`, `modelos`) e o tooltip traz os caminhos completos. O status fica vermelho quando o runtime crítico está ausente.

## Grupos da interface

### Modelo e visão

- **Família**: `Automática (GGUF)`, `Inkling 2 Mini`, `Qwen4 35B A3B` ou `Mistral 5 Nano 95B A7B`. O modo automático lê `general.architecture` do GGUF; a escolha manual serve como override.
- **Modelo**: caminho do GGUF principal/primeiro shard.
- **MMPROJ**: caminho do `mmproj` de visão. Habilitado apenas para Qwen4.
- **Perfil de quantização**: campo editável (`ARCANGEL_SETUP`), com sugestões `iq3xxs`, `q2`, `q4`, `nano-xxs`, `nano-hybrid`, `nano-q2`, `nano-q4`. Não converte pesos: o engine lê a quantização real do GGUF.

### Ambiente

- **Placa**: combo com as placas de `cards.tsv`.
- Resumo do ambiente e tooltip com caminhos.
- **Detectar caminhos**: refaz a detecção e atualiza a interface.

### Parâmetros

| Controle | Faixa | Observação |
|---|---|---|
| Contexto (`ARCANGEL_CTX`) | 8192–1000000 | Slider + campo digitável. |
| Chunk do prompt (`ARCANGEL_CHUNK`) | 128–4096 | Passos de 128. |
| BStage (`Q4_BSTAGE`) | 0–512 | Apenas Qwen4. |
| Margem VRAM (`Q4_MARGIN_MB`) | 0–2048 MiB | Apenas Qwen4. |
| RAM host experts (`Q4_HOST_GB`) | 3,0–128 GiB | Apenas Qwen4. |
| Slots do cache (`Q4_CACHE_SLOTS`) | 8–256 | Apenas Qwen4. |
| Draft K (`ARCANGEL_SPEC_K`) | 1–7 | Copy drafting. |
| MTP K (`ARCANGEL_MTP_K`) | 1–7 | Desabilitado no Inkling. |

### Opções

- **KV cache**: 4 ou 8 bits para Inkling/Qwen4; o Mistral 5 fica travado em 16 bits.
- **Porta**: 1024–65535 (`ARCANGEL_PORT`).
- **Experts CPU+GPU (`Q4_CPU_IQ`)**: no Qwen4 alterna `Q4_CPU_IQ=1` ou `Q4_NO_CPU=1`; no Mistral 5 vira **Experts CPU** (`ARCANGEL_MISTRAL5_CPU_EXPERTS=2` ou `0`); desabilitado no Inkling.
- **MTP**: desabilitado no Inkling.
- **Copy drafting**: controla `ARCANGEL_SPEC=copy`.
- **Log verboso**: controla `Q4_VERBOSE` no Qwen4.

## Comportamento por família

| Item | Inkling 2 Mini | Qwen4 35B A3B | Mistral 5 Nano 95B A7B |
|---|---|---|---|
| Arquitetura GGUF | `inkling2_loop` (ou desconhecida) | `qwen4exp` | `nemochonk` |
| KV cache | 4/8 bits (16 vira 8) | 4/8 bits | 16 bits forçado |
| MMPROJ/helper | Desabilitado | Suportado | Desabilitado |
| `Q4_*` / LowRam | Não exporta | Exporta | Não exporta |
| MTP | Desabilitado | Habilitado | Habilitado |
| Assets | `ARCANGEL_ASSETS` se encontrado | Não usa | Não usa |
| Perfil Mistral | Não usa | Não usa | Pode exportar `ARCANGEL_MISTRAL5_PROFILE` |
| CPU experts | Desabilitado | `Q4_CPU_IQ` / `Q4_NO_CPU` | `ARCANGEL_MISTRAL5_CPU_EXPERTS=2/0` |

### Perfil Mistral 5

Além de `ARCANGEL_MISTRAL5_MIXED=0`, o launcher exporta `ARCANGEL_MISTRAL5_PROFILE=profiles/nano-q4.routes` quando o perfil de quantização é `nano-xxs`/`IQ2_XXS` ou quando o nome do modelo contém `IQ2_XXS` com perfil genérico. Formatos aceitos pelo engine são os layouts `nemochonk` das recipes `nano-xxs`, `nano-hybrid`, `nano-q2` e `nano-q4`; consulte `docs/mistral5.md`.

### Compatibilidade dos GGUFs

- **Inkling**: recipes como `UD-Q2_K_XL`, `UD-Q4_K_XL`, `UD-IQ1_S`/`Q4_K_M`; formatos como `Q3_K_XL`, `IQ3_XXS` e `IQ4_XS` não são suportados.
- **Qwen4**: recipes `UD-Q2_K_XL`, `UD-IQ3_XXS`, `UD-Q4_K_XL`; modelos divididos exigem os dois shards e o primeiro deve ser selecionado.
- **Mistral 5**: apenas layouts `nemochonk` das recipes `nano-xxs` (IQ2_XXS), `nano-hybrid` (Seraph Hybrid 179), `nano-q2` (IQ2_M) e `nano-q4` (UD-Q4_K_XL). Consulte `docs/mistral5.md`.

## Ambiente gerado (`run.env`)

Variáveis comuns:

```bash
ARCANGEL_CARD=...          # somente se houver placa configurada/detectada
ARCANGEL_LIB=/caminho/build/libinkling.so
ARCANGEL_MODEL=/caminho/modelo.gguf
ARCANGEL_CTX=...
ARCANGEL_CHUNK=...
ARCANGEL_KV_BITS=...
ARCANGEL_SETUP="..."
ARCANGEL_SPEC=copy
ARCANGEL_SPEC_K=...
ARCANGEL_MTP=0|1
ARCANGEL_MTP_K=...
ARCANGEL_DFLASH2=off
ARCANGEL_PORT=...
ARCANGEL_REASONING=off
ARCANGEL_GPU_SAMPLE=1
```

Adicionais por família:

- **Qwen4**: `Q4_LOWRAM=1`, `Q4_HOST_GB`, `Q4_CACHE_SLOTS`, `Q4_CACHE_HOSTONLY=1`, `Q4_BSTAGE`, `Q4_CPU_IQ=1` ou `Q4_NO_CPU=1`, `Q4_MARGIN_MB`, `Q4_VERBOSE`, `ARCANGEL_VISION_PORT=5002`, `ARCANGEL_VISION_THREADS=16`, `ARCANGEL_VISION_CTX=4096`, `ARCANGEL_VISION_MAX_TOKENS=512`, `ARCANGEL_MMPROJ`, e `ARCANGEL_VISION_HELPER` quando há `mmproj` e helper.
- **Mistral 5**: `ARCANGEL_MISTRAL5_MIXED=0`, `ARCANGEL_MISTRAL5_CPU_EXPERTS=2|0`, e opcionalmente `ARCANGEL_MISTRAL5_PROFILE`.
- **Inkling**: `ARCANGEL_ASSETS` quando os assets são encontrados.

O launcher inicia o servidor com:

```bash
ARCANGEL_CONFIG=/caminho/run.env bash server/run.sh
```

## Validações antes de iniciar

O launcher não inicia o processo e mostra erro no status/log quando:

- `server/run.sh` não existe;
- `build/libinkling.so` não existe;
- `server/.venv/bin/python` está ausente;
- o modelo está vazio ou não existe;
- no Qwen4, o `mmproj` preenchido não existe;
- no Qwen4 com `mmproj`, o helper `ink-vision` não é encontrado;
- no Inkling, `tokenizer.json`/`chat_template.jinja` não são encontrados.

Falhas de runtime crítico mostram `Configuração incompleta — veja o log` (ou `Incomplete setup — see the log` em inglês).

## Log e status

O log ao vivo recebe a saída do servidor e também registra:

- caminhos de configuração e ambiente detectado;
- família/arquitetura GGUF;
- modelo, `mmproj`, perfil de quantização, parâmetros e comando iniciado;
- URL quando o servidor está ouvindo;
- troca para o caminho CPU+GPU quando aplicável;
- encerramento, código de saída e envio de `SIGKILL` após 5 s sem término.

Os botões **Iniciar** e **Parar** controlam o processo; durante a execução os controles de configuração ficam desabilitados. Ao fechar a janela, o estado é salvo e o servidor é encerrado.

## Solução de problemas

- **`Configuração incompleta — veja o log`**: falta `run.sh`, `libinkling.so` ou `server/.venv/bin/python`. Compile com `install.sh`/`make` ou recrie o venv.
- **Nenhum modelo encontrado**: use **Escolher...**, defina `ARCANGEL_MODEL`/`ARCANGEL_MODEL_DIR` ou coloque os GGUFs em `~/.local/share/arcangel/models`.
- **`Helper ink-vision ausente`**: compile o alvo `ink-vision` ou defina `ARCANGEL_VISION_HELPER`.
- **`Assets do Inkling ausentes`**: defina `ARCANGEL_ASSETS` ou instale `tokenizer.json` e `chat_template.jinja` em `~/.local/share/arcangel/assets`.
- **Qwen4 não carrega**: confira se selecionou o primeiro shard e se o segundo shard está na mesma pasta.
- **Mistral 5 com KV travado em 16**: comportamento esperado.
- **Helper de visão não detectado**: verifique se `build/ink-vision` existe e é executável, ou aponte `ARCANGEL_VISION_HELPER` para o binário correto.
