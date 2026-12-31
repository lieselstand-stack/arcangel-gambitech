#!/usr/bin/env python3
"""Launcher grafico simplificado do arcangel-gambitech (PySide6).

- Config propria e separada: ~/.config/arcangel-gambitech/launcher.json
- Gera ~/.config/arcangel-gambitech/run.env a cada inicio; nao le nem altera
  ~/.config/arcangel/arcangel.env nem o .env do repositorio.
- Sliders para os parametros principais, campo digitavel para o contexto,
  botao de idioma PT/EN, botoes Iniciar/Parar/Resetar e log ao vivo.
"""
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

from PySide6.QtCore import Qt, QProcess, QProcessEnvironment, QTimer
from PySide6.QtGui import QFont, QIcon, QPixmap, QTextCursor
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QPlainTextEdit,
    QPushButton,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

ROOT = Path(__file__).resolve().parent
RUN_SH = ROOT / "server" / "run.sh"
CONF_DIR = Path(os.environ.get("XDG_CONFIG_HOME", str(Path.home() / ".config"))) / "arcangel-gambitech"
STATE_FILE = CONF_DIR / "launcher.json"
RUN_ENV = CONF_DIR / "run.env"
LAUNCHER_ICON = ROOT / "icons" / "launcher.png"
HEADER_LOGO_SIZE = 88

# Sem caminhos fixos de maquina: o modelo/mmproj vem do launcher.json ou da
# deteccao automatica (pasta de modelos, ARCANGEL_MODEL, Escolher...).
MODEL = ""
MMPROJ = ""

# general.architecture -> familia suportada pelo servidor/engine
FAMILY_KEYS = [
    ("auto", "family_auto"),
    ("inkling", "family_inkling"),
    ("qwen4", "family_qwen4"),
    ("mistral5", "family_mistral5"),
]
FAMILIES = ("inkling", "qwen4", "mistral5")

FALLBACK_HELPERS = [
    ROOT / "build" / "ink-vision",
    ROOT.parent / "arcangel-vision" / "build" / "ink-vision",
    ROOT.parent.parent / "arcangel-vision" / "build" / "ink-vision",
    Path.home() / "arcangel-vision" / "build" / "ink-vision",
    Path.home() / ".local" / "bin" / "ink-vision",
]

DEFAULTS = {
    "family": "auto",
    "card": "",
    "model": MODEL,
    "mmproj": MMPROJ,
    "quant_profile": "iq3xxs",
    "ctx": 90112,
    "chunk": 512,
    "host_gb": 9.0,
    "slots": 52,
    "bstage": 0,
    "margin": 100,
    "spec_k": 4,
    "mtp_k": 3,
    "kv_bits": 4,
    "port": 5001,
    "cpu_iq": True,
    "mtp": False,
    "copy_spec": True,
    "verbose": True,
    "lang": "pt",
}

GRAY = "#888888"
GREEN = "#2e9d4f"
ORANGE = "#d98b00"
RED = "#cc3333"

TEXTS = {
    "pt": {
        "window_title": "ArcAngel Gambitech — Launcher",
        "btn_reset": "Resetar",
        "btn_stop": "Parar",
        "btn_start": "Iniciar",
        "lang_button": "EN",
        "lang_tooltip": "Mudar para English",
        "group_model": "Modelo e visão",
        "group_env": "Ambiente",
        "group_params": "Parâmetros",
        "group_options": "Opções",
        "group_log": "Log do servidor",
        "family_label": "Família:",
        "family_auto": "Automática (GGUF)",
        "family_inkling": "Inkling 2 Mini",
        "family_qwen4": "Qwen4 35B A3B",
        "family_mistral5": "Mistral 5 Nano 95B A7B",
        "family_tooltip": "Detecta a família pelo campo general.architecture do GGUF; escolha manualmente só para forçar.",
        "detected_arch": "GGUF: {arch} → {family}",
        "detected_unknown_arch": "GGUF sem arquitetura",
        "detected_missing": "GGUF não encontrado",
        "arch_unknown": "desconhecida",
        "mmproj_disabled_tip": "Imagens (mmproj) são suportadas apenas no Qwen4.",
        "kv_mistral_locked_tip": "Mistral 5 Nano usa KV cache de 16 bits.",
        "chk_cpu_mistral": "Experts CPU (ARCANGEL_MISTRAL5_CPU_EXPERTS=2)",
        "model_label": "Modelo:",
        "mmproj_label": "MMPROJ:",
        "quant_label": "Perfil de quantização:",
        "quant_hint": "ARCANGEL_SETUP",
        "browse_button": "Escolher...",
        "browse_model_title": "Escolher modelo GGUF",
        "browse_mmproj_title": "Escolher MMPROJ GGUF",
        "file_filter": "GGUF (*.gguf);;Todos os arquivos (*)",
        "model_tooltip": "Caminho do primeiro shard/arquivo GGUF do modelo.",
        "mmproj_tooltip": "Caminho do mmproj GGUF de visão (opcional; vazio desativa).",
        "quant_tooltip": "Perfil/setup do modelo (ex.: iq3xxs, q2, q4). O engine lê a quantização real dos pesos do GGUF; o KV cache é ajustado em Opções.",
        "card_label": "Placa:",
        "card_tooltip": "Placa detectada pelo lspci/sysfs usando cards.tsv; pode ser trocada manualmente.",
        "detect_button": "Detectar caminhos",
        "detect_tooltip": "Detecta placa, libinkling.so, servidor, helper, assets e modelos GGUF nos locais padrão.",
        "env_summary": "lib {lib} · servidor {server} · helper {helper} · assets {assets} · modelos {models}",
        "env_ok": "ok",
        "env_missing": "ausente",
        "env_repo": "Repositório",
        "env_run_sh": "run.sh",
        "env_lib": "libinkling.so",
        "env_server_python": "Python do servidor",
        "env_helper": "Helper ink-vision",
        "env_assets": "Assets do Inkling",
        "env_card": "Placa",
        "env_models": "Modelos GGUF detectados",
        "card_src_detected": "detectada",
        "card_src_env": "configurada por ARCANGEL_CARD",
        "card_src_none": "não detectada",
        "log_detect_summary": "Ambiente: placa {card} ({card_src}) | lib {lib} | servidor {srv} | helper {helper} | assets {assets}\n",
        "log_detect_models": "Modelos GGUF detectados: {count}\n",
        "log_detect_model_item": "  modelo: {path}\n",
        "log_detect_none": "Nenhum modelo GGUF encontrado nas pastas padrão; use Escolher... ou defina ARCANGEL_MODEL_DIR.\n",
        "log_detect_auto": "Modelo detectado automaticamente: {model}\n",
        "log_detect_auto_mmproj": "MMPROJ detectado automaticamente: {mmproj}\n",
        "log_run_sh_missing": "run.sh não encontrado: {path}\n",
        "log_lib_missing": "libinkling.so não encontrado: {path} (compile com install.sh ou make).\n",
        "log_server_env_missing": "Python do servidor ausente: {path} (rode install.sh ou crie server/.venv).\n",
        "slider_ctx": "Contexto",
        "slider_bstage": "BStage",
        "slider_chunk": "Chunk do prompt",
        "slider_margin": "Margem VRAM",
        "slider_host_gb": "RAM host experts",
        "slider_spec_k": "Draft K (copy)",
        "slider_slots": "Slots do cache",
        "slider_mtp_k": "MTP K",
        "tip_ctx": "Até 1.000.000 tokens; digite um valor exato ou use o slider.",
        "tip_bstage": "BStage (0–512).",
        "tip_chunk": "Chunk do prompt: 128–4096.",
        "tip_margin": "Margem de VRAM: 0–2048 MiB (2 GiB).",
        "tip_host_gb": "Orçamento de RAM host para experts: até 128 GiB.",
        "tip_spec_k": "Draft K do copy drafting (1–7).",
        "tip_slots": "Slots de cache por camada: até 256 (nº de experts do Qwen4).",
        "tip_mtp_k": "MTP K (1–7).",
        "kv_label": "KV cache:",
        "port_label": "Porta:",
        "chk_cpu": "Experts CPU+GPU (Q4_CPU_IQ)",
        "chk_mtp": "MTP",
        "chk_copy": "Copy drafting",
        "chk_verbose": "Log verboso",
        "config_hint": "config própria: {path}",
        "status_stopped": "Parado",
        "status_model_missing": "Modelo vazio ou não encontrado",
        "status_mmproj_missing": "MMPROJ não encontrado",
        "status_helper_missing": "Helper ink-vision ausente",
        "status_assets_missing": "Assets do Inkling ausentes (tokenizer/chat template)",
        "status_config_incomplete": "Configuração incompleta — veja o log",
        "status_write_error": "Erro ao escrever config",
        "status_loading": "Carregando modelo...",
        "status_stopping": "Parando...",
        "status_listening": "No ar em {url}",
        "status_starting_api": "Inicializando API...",
        "status_start_failed": "Falha ao iniciar",
        "status_error_code": "Erro (código {code}) — veja o log",
        "log_ready": "Pronto. Ajuste os parâmetros e clique em Iniciar.\n",
        "log_paths": "Config do launcher: {state}\nEnv gerada: {run_env}\n\n",
        "log_model_missing": "Modelo vazio ou não encontrado: {path}\n",
        "log_mmproj_missing": "MMPROJ não encontrado: {path}\n",
        "log_helper_missing": "Helper ink-vision nao encontrado.\nCompile com: cmake --build \"{build}\" --target ink-vision -j\n",
        "log_assets_missing": "Assets do Inkling ausentes (tokenizer.json e chat_template.jinja). Defina ARCANGEL_ASSETS ou instale em ~/.local/share/arcangel/assets.\n",
        "log_write_error": "Erro ao escrever {path}: {err}\n",
        "log_starting": "Config: {run_env}\nHelper: {helper}\n",
        "log_family": "Família: {family} (GGUF: {arch})\n",
        "log_model": "Modelo: {model}\nMMPROJ: {mmproj}\nPerfil de quantização: {quant}\n\n",
        "none": "(nenhum)",
        "not_applicable": "(não se aplica)",
        "log_params": "Porta: {port} | ctx {ctx} | chunk {chunk} | CPU+GPU {cpu} | MTP {mtp}\n",
        "log_command": "$ bash {run_sh}\n\n",
        "log_cpu_path": "  -> caminho CPU+GPU ativo\n",
        "log_force_kill": "\n[processo nao terminou em 5 s; enviando SIGKILL]\n",
        "log_start_failed": "Falha ao iniciar o processo: {err}\n",
        "log_server_stopped": "\n[servidor parado]\n",
        "log_server_exited": "\n[servidor encerrado]\n",
        "log_server_error": "\n[servidor encerrou com codigo {code}]\n",
        "on": "on",
        "off": "off",
    },
    "en": {
        "window_title": "ArcAngel Gambitech — Launcher",
        "btn_reset": "Reset",
        "btn_stop": "Stop",
        "btn_start": "Start",
        "lang_button": "PT",
        "lang_tooltip": "Mudar para Português",
        "group_model": "Model and vision",
        "group_env": "Environment",
        "group_params": "Parameters",
        "group_options": "Options",
        "group_log": "Server log",
        "family_label": "Family:",
        "family_auto": "Automatic (GGUF)",
        "family_inkling": "Inkling 2 Mini",
        "family_qwen4": "Qwen4 35B A3B",
        "family_mistral5": "Mistral 5 Nano 95B A7B",
        "family_tooltip": "Detects the family from the GGUF general.architecture field; choose manually only to override.",
        "detected_arch": "GGUF: {arch} → {family}",
        "detected_unknown_arch": "GGUF without architecture",
        "detected_missing": "GGUF not found",
        "arch_unknown": "unknown",
        "mmproj_disabled_tip": "Images (mmproj) are supported with Qwen4 only.",
        "kv_mistral_locked_tip": "Mistral 5 Nano uses a 16-bit KV cache.",
        "chk_cpu_mistral": "CPU experts (ARCANGEL_MISTRAL5_CPU_EXPERTS=2)",
        "model_label": "Model:",
        "mmproj_label": "MMPROJ:",
        "quant_label": "Quantization profile:",
        "quant_hint": "ARCANGEL_SETUP",
        "browse_button": "Browse...",
        "browse_model_title": "Choose GGUF model",
        "browse_mmproj_title": "Choose MMPROJ GGUF",
        "file_filter": "GGUF (*.gguf);;All files (*)",
        "model_tooltip": "Path to the model's first shard/GGUF file.",
        "mmproj_tooltip": "Path to the vision mmproj GGUF (optional; empty disables).",
        "quant_tooltip": "Model profile/setup (e.g. iq3xxs, q2, q4). The engine reads the actual weight quantization from the GGUF; KV cache is set in Options.",
        "card_label": "Card:",
        "card_tooltip": "Card detected via lspci/sysfs using cards.tsv; can be changed manually.",
        "detect_button": "Detect paths",
        "detect_tooltip": "Detects card, libinkling.so, server, helper, assets and GGUF models in standard locations.",
        "env_summary": "lib {lib} · server {server} · helper {helper} · assets {assets} · models {models}",
        "env_ok": "ok",
        "env_missing": "missing",
        "env_repo": "Repository",
        "env_run_sh": "run.sh",
        "env_lib": "libinkling.so",
        "env_server_python": "Server Python",
        "env_helper": "ink-vision helper",
        "env_assets": "Inkling assets",
        "env_card": "Card",
        "env_models": "Detected GGUF models",
        "card_src_detected": "detected",
        "card_src_env": "set by ARCANGEL_CARD",
        "card_src_none": "not detected",
        "log_detect_summary": "Environment: card {card} ({card_src}) | lib {lib} | server {srv} | helper {helper} | assets {assets}\n",
        "log_detect_models": "Detected GGUF models: {count}\n",
        "log_detect_model_item": "  model: {path}\n",
        "log_detect_none": "No GGUF model found in standard folders; use Browse... or set ARCANGEL_MODEL_DIR.\n",
        "log_detect_auto": "Model detected automatically: {model}\n",
        "log_detect_auto_mmproj": "MMPROJ detected automatically: {mmproj}\n",
        "log_run_sh_missing": "run.sh not found: {path}\n",
        "log_lib_missing": "libinkling.so not found: {path} (build with install.sh or make).\n",
        "log_server_env_missing": "Server Python missing: {path} (run install.sh or create server/.venv).\n",
        "slider_ctx": "Context",
        "slider_bstage": "BStage",
        "slider_chunk": "Prompt chunk",
        "slider_margin": "VRAM margin",
        "slider_host_gb": "Host expert RAM",
        "slider_spec_k": "Draft K (copy)",
        "slider_slots": "Cache slots",
        "slider_mtp_k": "MTP K",
        "tip_ctx": "Up to 1,000,000 tokens; type an exact value or use the slider.",
        "tip_bstage": "BStage (0–512).",
        "tip_chunk": "Prompt chunk: 128–4096.",
        "tip_margin": "VRAM margin: 0–2048 MiB (2 GiB).",
        "tip_host_gb": "Host RAM budget for experts: up to 128 GiB.",
        "tip_spec_k": "Copy drafting K (1–7).",
        "tip_slots": "Cache slots per layer: up to 256 (Qwen4 expert count).",
        "tip_mtp_k": "MTP K (1–7).",
        "kv_label": "KV cache:",
        "port_label": "Port:",
        "chk_cpu": "CPU+GPU experts (Q4_CPU_IQ)",
        "chk_mtp": "MTP",
        "chk_copy": "Copy drafting",
        "chk_verbose": "Verbose log",
        "config_hint": "own config: {path}",
        "status_stopped": "Stopped",
        "status_model_missing": "Model empty or not found",
        "status_mmproj_missing": "MMPROJ not found",
        "status_helper_missing": "ink-vision helper missing",
        "status_assets_missing": "Inkling assets missing (tokenizer/chat template)",
        "status_config_incomplete": "Incomplete setup — see the log",
        "status_write_error": "Error writing config",
        "status_loading": "Loading model...",
        "status_stopping": "Stopping...",
        "status_listening": "Listening on {url}",
        "status_starting_api": "Starting API...",
        "status_start_failed": "Failed to start",
        "status_error_code": "Error (code {code}) — see the log",
        "log_ready": "Ready. Adjust the parameters and click Start.\n",
        "log_paths": "Launcher config: {state}\nGenerated env: {run_env}\n\n",
        "log_model_missing": "Model empty or not found: {path}\n",
        "log_mmproj_missing": "MMPROJ not found: {path}\n",
        "log_helper_missing": "ink-vision helper not found.\nBuild with: cmake --build \"{build}\" --target ink-vision -j\n",
        "log_assets_missing": "Inkling assets missing (tokenizer.json and chat_template.jinja). Set ARCANGEL_ASSETS or install into ~/.local/share/arcangel/assets.\n",
        "log_write_error": "Error writing {path}: {err}\n",
        "log_starting": "Config: {run_env}\nHelper: {helper}\n",
        "log_family": "Family: {family} (GGUF: {arch})\n",
        "log_model": "Model: {model}\nMMPROJ: {mmproj}\nQuantization profile: {quant}\n\n",
        "none": "(none)",
        "not_applicable": "(not applicable)",
        "log_params": "Port: {port} | ctx {ctx} | chunk {chunk} | CPU+GPU {cpu} | MTP {mtp}\n",
        "log_command": "$ bash {run_sh}\n\n",
        "log_cpu_path": "  -> CPU+GPU path active\n",
        "log_force_kill": "\n[process did not exit in 5 s; sending SIGKILL]\n",
        "log_start_failed": "Failed to start process: {err}\n",
        "log_server_stopped": "\n[server stopped]\n",
        "log_server_exited": "\n[server exited]\n",
        "log_server_error": "\n[server exited with code {code}]\n",
        "on": "on",
        "off": "off",
    },
}


def is_exec(path):
    return path.is_file() and os.access(path, os.X_OK)


def load_cards():
    cards = []
    try:
        for line in (ROOT / "cards.tsv").read_text(encoding="utf-8", errors="replace").splitlines():
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            cols = line.split("\t")
            if len(cols) < 8:
                continue
            cid = cols[0].strip()
            if not cid:
                continue
            name = cols[8].strip() if len(cols) > 8 else cid
            cards.append({"id": cid, "match": cols[7].strip(), "name": name})
    except OSError:
        pass
    return cards


def detect_card(cards=None):
    cards = load_cards() if cards is None else cards
    ids = {c["id"] for c in cards}
    env = os.environ.get("ARCANGEL_CARD", "").strip()
    if env and (not ids or env in ids):
        return env, "env"
    texts = []
    try:
        res = subprocess.run(
            ["lspci", "-nn"], capture_output=True, text=True, timeout=2, check=False
        )
        if res.stdout:
            texts.append(res.stdout)
    except (OSError, subprocess.SubprocessError):
        pass
    try:
        for dev in Path("/sys/bus/pci/devices").iterdir():
            try:
                vendor = (dev / "vendor").read_text().strip().lower()
                device = (dev / "device").read_text().strip().lower()
                if vendor.startswith("0x"):
                    vendor = vendor[2:]
                if device.startswith("0x"):
                    device = device[2:]
                texts.append(f"{vendor}:{device}")
            except OSError:
                continue
    except OSError:
        pass
    blob = "\n".join(texts)
    if blob:
        for card in cards:
            match = card.get("match") or ""
            if not match:
                continue
            try:
                if re.search(match, blob, re.I):
                    return card["id"], "detected"
            except re.error:
                continue
    return "", "none"


def find_server_python():
    path = ROOT / "server" / ".venv" / "bin" / "python"
    return path if is_exec(path) else None


def find_helper():
    env = os.environ.get("ARCANGEL_VISION_HELPER", "").strip()
    if env:
        path = Path(env)
        if is_exec(path):
            return path
    candidates = list(FALLBACK_HELPERS)
    found = shutil.which("ink-vision")
    if found:
        candidates.append(Path(found))
    for path in candidates:
        if is_exec(path):
            return path
    return None


def find_model_dirs():
    dirs = []

    def add(path):
        try:
            key = str(Path(path).expanduser())
        except (OSError, RuntimeError):
            return
        if key not in dirs:
            dirs.append(key)

    env_dirs = os.environ.get("ARCANGEL_MODEL_DIRS", "")
    for item in env_dirs.split(os.pathsep):
        if item.strip():
            add(item.strip())
    for key in ("ARCANGEL_MODEL_DIR", "ARCANGEL_MODELS_DIR"):
        val = os.environ.get(key, "").strip()
        if val:
            add(val)
    data_home = Path(os.environ.get("XDG_DATA_HOME", str(Path.home() / ".local" / "share")))
    add(data_home / "arcangel" / "models")
    add(ROOT / "models")
    add(ROOT.parent / "models")
    add(Path.cwd() / "models")
    add("/models")
    return [Path(d) for d in dirs]


def find_models():
    found = []
    seen = set()

    def add(path):
        try:
            p = Path(path).expanduser()
            if not p.is_file():
                return
            key = str(p.resolve())
        except (OSError, RuntimeError):
            return
        low = p.name.lower()
        if not low.endswith(".gguf") or "mmproj" in low:
            return
        m = re.search(r"-(\d{5})-of-(\d{5})\.gguf$", low)
        if m and m.group(1) != "00001":
            return
        if key in seen:
            return
        seen.add(key)
        found.append(p)

    env_model = os.environ.get("ARCANGEL_MODEL", "").strip()
    if env_model:
        add(env_model)
    for base in find_model_dirs():
        if not base.is_dir():
            continue
        try:
            for root_dir, dirnames, filenames in os.walk(base, followlinks=False):
                rel = Path(root_dir).relative_to(base)
                if len(rel.parts) >= 4:
                    dirnames[:] = []
                dirnames[:] = sorted(
                    d for d in dirnames if not d.startswith(".") and d not in ("__pycache__", "build", ".venv")
                )
                for name in sorted(filenames):
                    add(Path(root_dir) / name)
                    if len(found) >= 500:
                        return found
        except OSError:
            continue
    return found


def find_mmproj_for(model):
    if not model:
        return None
    parent = Path(str(model)).expanduser().parent
    if not parent.is_dir():
        return None
    candidates = []
    try:
        candidates = sorted(p for p in parent.glob("*.gguf") if "mmproj" in p.name.lower())
    except OSError:
        return None
    if not candidates:
        return None
    for p in candidates:
        if p.name.lower() == "mmproj-f16.gguf":
            return str(p)
    return str(candidates[0])


def detect_environment():
    cards = load_cards()
    card, card_source = detect_card(cards)
    lib = ROOT / "build" / "libinkling.so"
    return {
        "repo": ROOT,
        "run_sh": RUN_SH,
        "run_sh_ok": RUN_SH.is_file(),
        "lib": lib,
        "lib_ok": lib.is_file(),
        "server_python": find_server_python(),
        "helper": find_helper(),
        "assets": find_assets(),
        "card": card,
        "card_source": card_source,
        "cards": cards,
        "models": find_models(),
    }


def gguf_arch(path):
    """general.architecture of a GGUF file ("" when it cannot be read)."""
    try:
        with open(path, "rb") as f:
            if f.read(4) != b"GGUF":
                return ""
            f.read(4 + 8)
            nkv = int.from_bytes(f.read(8), "little")
            sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
            for _ in range(min(nkv, 64)):
                k = f.read(int.from_bytes(f.read(8), "little")).decode("utf-8", "replace")
                t = int.from_bytes(f.read(4), "little")
                if t == 8:
                    v = f.read(int.from_bytes(f.read(8), "little")).decode("utf-8", "replace")
                    if k == "general.architecture":
                        return v
                elif t in sizes:
                    f.read(sizes[t])
                else:
                    return ""
    except (OSError, ValueError):
        pass
    return ""


def family_from_arch(arch):
    if arch == "qwen4exp":
        return "qwen4"
    if arch == "nemochonk":
        return "mistral5"
    return "inkling"


def effective_family(vals):
    model = vals.get("model", MODEL)
    arch = gguf_arch(model)
    sel = vals.get("family", "auto")
    if sel in FAMILIES:
        return sel, arch
    return family_from_arch(arch), arch


def find_assets():
    """Directory with tokenizer.json and chat_template.jinja (Inkling assets)."""
    candidates = []
    env = os.environ.get("ARCANGEL_ASSETS", "").strip()
    if env:
        candidates.append(Path(env))
    data_home = Path(os.environ.get("XDG_DATA_HOME", str(Path.home() / ".local" / "share")))
    candidates.append(data_home / "arcangel" / "assets")
    candidates.append(ROOT / "assets")
    candidates.append(ROOT / "server")
    for folder in candidates:
        if (folder / "tokenizer.json").is_file() and (folder / "chat_template.jinja").is_file():
            return folder
    return None


def launcher_icon():
    """QIcon do launcher (vazio se o PNG ainda nao existir)."""
    if LAUNCHER_ICON.is_file():
        return QIcon(str(LAUNCHER_ICON))
    return QIcon()


def quote_env(value):
    s = str(value)
    return '"' + s.replace("\\", "\\\\").replace('"', '\\"') + '"'


def build_env(vals, helper):
    model = vals.get("model", "")
    family, arch = effective_family(vals)
    kv_bits = int(vals["kv_bits"])
    if family == "mistral5":
        kv_bits = 16
    elif kv_bits not in (4, 8):
        kv_bits = 8
    quant = vals.get("quant_profile", "iq3xxs")
    card = str(vals.get("card", "") or "").strip()
    lines = [
        "# Gerado pelo launcher grafico do arcangel-gambitech.",
        f"# Familia: {family} (GGUF: {arch or 'desconhecida'})",
    ]
    if card:
        lines.append(f"export ARCANGEL_CARD={card}")
    lines += [
        f"export ARCANGEL_LIB={quote_env(ROOT / 'build' / 'libinkling.so')}",
        f"export ARCANGEL_MODEL={quote_env(model)}",
        f"export ARCANGEL_CTX={int(vals['ctx'])}",
        f"export ARCANGEL_CHUNK={int(vals['chunk'])}",
        f"export ARCANGEL_KV_BITS={kv_bits}",
        f"export ARCANGEL_SETUP={quote_env(quant)}",
        f"export ARCANGEL_SPEC={'copy' if vals['copy_spec'] else ''}",
        f"export ARCANGEL_SPEC_K={int(vals['spec_k'])}",
        f"export ARCANGEL_MTP={1 if vals['mtp'] else 0}",
        f"export ARCANGEL_MTP_K={int(vals['mtp_k'])}",
        "export ARCANGEL_DFLASH2=off",
        f"export ARCANGEL_PORT={int(vals['port'])}",
        "export ARCANGEL_REASONING=off",
        "export ARCANGEL_GPU_SAMPLE=1",
    ]
    if family == "qwen4":
        mmproj = str(vals.get("mmproj", "") or "")
        lines += [
            "export Q4_LOWRAM=1",
            f"export Q4_HOST_GB={float(vals['host_gb']):.1f}",
            f"export Q4_CACHE_SLOTS={int(vals['slots'])}",
            "export Q4_CACHE_HOSTONLY=1",
            f"export Q4_BSTAGE={int(vals['bstage'])}",
            "export Q4_CPU_IQ=1" if vals["cpu_iq"] else "export Q4_NO_CPU=1",
            f"export Q4_MARGIN_MB={int(vals['margin'])}",
            f"export Q4_VERBOSE={1 if vals['verbose'] else 0}",
            "export ARCANGEL_VISION_PORT=5002",
            "export ARCANGEL_VISION_THREADS=16",
            "export ARCANGEL_VISION_CTX=4096",
            "export ARCANGEL_VISION_MAX_TOKENS=512",
            f"export ARCANGEL_MMPROJ={quote_env(mmproj)}",
        ]
        if mmproj and helper is not None:
            lines.append(f"export ARCANGEL_VISION_HELPER={quote_env(helper)}")
    elif family == "mistral5":
        lines += [
            "export ARCANGEL_MISTRAL5_MIXED=0",
            f"export ARCANGEL_MISTRAL5_CPU_EXPERTS={2 if vals['cpu_iq'] else 0}",
        ]
        qp = str(quant).lower()
        model_name = Path(str(model)).name.upper()
        needs_profile = qp in ("nano-xxs", "iq2_xxs", "iq2xxs") or (
            qp in ("iq3xxs", "q2", "q4") and "IQ2_XXS" in model_name
        )
        profile = ROOT / "profiles" / "nano-q4.routes"
        if needs_profile and profile.is_file():
            lines.append(f"export ARCANGEL_MISTRAL5_PROFILE={quote_env(profile)}")
    else:  # inkling
        assets = find_assets()
        if assets is not None:
            lines.append(f"export ARCANGEL_ASSETS={quote_env(assets)}")
    return "\n".join(lines) + "\n"


class LauncherWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.resize(1040, 840)
        self.setMinimumSize(920, 720)
        icon = launcher_icon()
        if not icon.isNull():
            self.setWindowIcon(icon)

        self.lang = "pt"
        self.sliders = {}
        self._env_info = {}
        self._auto_model = False
        self._auto_mmproj = ""
        self._stop_requested = False
        self._log_is_pristine = True
        self._out_buf = ""
        self._status_key = "status_stopped"
        self._status_color = GRAY
        self._status_kwargs = {}
        self.proc = QProcess(self)
        self.proc.setProcessChannelMode(QProcess.MergedChannels)
        self._family_timer = QTimer(self)
        self._family_timer.setSingleShot(True)
        self._family_timer.setInterval(250)
        self._family_timer.timeout.connect(self._apply_family_ui)
        self._current_family = "inkling"

        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(14, 12, 14, 12)
        root.setSpacing(10)

        # Header: icon + status + buttons
        header = QHBoxLayout()
        self.logo_label = QLabel()
        if LAUNCHER_ICON.is_file():
            pix = QPixmap(str(LAUNCHER_ICON))
            if not pix.isNull():
                self.logo_label.setPixmap(pix.scaled(
                    HEADER_LOGO_SIZE, HEADER_LOGO_SIZE,
                    Qt.KeepAspectRatio, Qt.SmoothTransformation,
                ))
                self.logo_label.setFixedSize(HEADER_LOGO_SIZE, HEADER_LOGO_SIZE)
                self.logo_label.setToolTip("ArcAngel Gambitech")
                header.addWidget(self.logo_label)
        self.status_label = QLabel()
        self.status_label.setTextFormat(Qt.RichText)
        header.addWidget(self.status_label)
        header.addStretch(1)
        self.btn_lang = QPushButton()
        self.btn_lang.setMinimumWidth(48)
        self.btn_reset = QPushButton()
        self.btn_stop = QPushButton()
        self.btn_start = QPushButton()
        self.btn_start.setObjectName("start")
        self.btn_start.setStyleSheet("QPushButton#start { font-weight: bold; min-width: 90px; padding: 6px; }")
        self.btn_stop.setMinimumWidth(80)
        self.btn_reset.setMinimumWidth(80)
        header.addWidget(self.btn_lang)
        header.addWidget(self.btn_reset)
        header.addWidget(self.btn_stop)
        header.addWidget(self.btn_start)
        root.addLayout(header)

        # Model and vision: paths + quantization profile
        self.grp_model = QGroupBox()
        mgrid = QGridLayout(self.grp_model)
        mgrid.setHorizontalSpacing(8)
        mgrid.setVerticalSpacing(8)
        self.lbl_family = QLabel()
        self.family_combo = QComboBox()
        for fid, key in FAMILY_KEYS:
            self.family_combo.addItem(self.t(key), fid)
        self.detected_label = QLabel()
        self.detected_label.setStyleSheet(f"color: {GRAY};")
        mgrid.addWidget(self.lbl_family, 0, 0)
        mgrid.addWidget(self.family_combo, 0, 1, Qt.AlignLeft)
        mgrid.addWidget(self.detected_label, 0, 2, Qt.AlignRight)
        self.lbl_model = QLabel()
        self.model_edit = QLineEdit()
        self.btn_model_browse = QPushButton()
        mgrid.addWidget(self.lbl_model, 1, 0)
        mgrid.addWidget(self.model_edit, 1, 1)
        mgrid.addWidget(self.btn_model_browse, 1, 2)
        self.lbl_mmproj = QLabel()
        self.mmproj_edit = QLineEdit()
        self.btn_mmproj_browse = QPushButton()
        mgrid.addWidget(self.lbl_mmproj, 2, 0)
        mgrid.addWidget(self.mmproj_edit, 2, 1)
        mgrid.addWidget(self.btn_mmproj_browse, 2, 2)
        self.lbl_quant = QLabel()
        self.quant_combo = QComboBox()
        self.quant_combo.setEditable(True)
        self.quant_combo.addItems(["iq3xxs", "q2", "q4", "nano-xxs", "nano-hybrid", "nano-q2", "nano-q4"])
        self.quant_combo.setMinimumWidth(160)
        self.quant_hint = QLabel()
        self.quant_hint.setStyleSheet(f"color: {GRAY};")
        mgrid.addWidget(self.lbl_quant, 3, 0)
        mgrid.addWidget(self.quant_combo, 3, 1, Qt.AlignLeft)
        mgrid.addWidget(self.quant_hint, 3, 2, Qt.AlignRight)
        mgrid.setColumnStretch(1, 1)
        root.addWidget(self.grp_model)

        # Environment: card + detected paths
        self.grp_env = QGroupBox()
        ehl = QHBoxLayout(self.grp_env)
        ehl.setContentsMargins(9, 8, 9, 8)
        ehl.setSpacing(8)
        self.lbl_card = QLabel()
        self.card_combo = QComboBox()
        for card in load_cards():
            self.card_combo.addItem(f"{card['id']} — {card['name']}", card["id"])
        self.card_combo.setMinimumWidth(210)
        self.env_label = QLabel()
        self.env_label.setStyleSheet(f"color: {GRAY};")
        self.btn_detect = QPushButton()
        ehl.addWidget(self.lbl_card)
        ehl.addWidget(self.card_combo)
        ehl.addWidget(self.env_label, 1)
        ehl.addWidget(self.btn_detect)
        root.addWidget(self.grp_env)

        # Parameters: 2-column slider grid
        self.grp_params = QGroupBox()
        grid = QGridLayout(self.grp_params)
        grid.setHorizontalSpacing(8)
        grid.setVerticalSpacing(8)
        grid.setColumnMinimumWidth(3, 22)
        grid.setColumnStretch(1, 1)
        grid.setColumnStretch(5, 1)
        self._add_slider(
            grid, "ctx", 0, 0, "slider_ctx", 8192, 1000000, 1024, 1, " tok",
            editable=True, snap=False, tip_key="tip_ctx",
        )
        self._add_slider(
            grid, "bstage", 0, 4, "slider_bstage", 0, 512, 32, 1, "",
            tip_key="tip_bstage",
        )
        self._add_slider(
            grid, "chunk", 1, 0, "slider_chunk", 128, 4096, 128, 1, "",
            tip_key="tip_chunk",
        )
        self._add_slider(
            grid, "margin", 1, 4, "slider_margin", 0, 2048, 10, 1, " MiB",
            tip_key="tip_margin",
        )
        self._add_slider(
            grid, "host_gb", 2, 0, "slider_host_gb", 30, 1280, 5, 10, " GiB",
            tip_key="tip_host_gb",
        )
        self._add_slider(
            grid, "spec_k", 2, 4, "slider_spec_k", 1, 7, 1, 1, "",
            tip_key="tip_spec_k",
        )
        self._add_slider(
            grid, "slots", 3, 0, "slider_slots", 8, 256, 4, 1, "",
            tip_key="tip_slots",
        )
        self._add_slider(
            grid, "mtp_k", 3, 4, "slider_mtp_k", 1, 7, 1, 1, "",
            tip_key="tip_mtp_k",
        )
        root.addWidget(self.grp_params)

        # Options
        self.grp_opts = QGroupBox()
        opts = QGridLayout(self.grp_opts)
        opts.setHorizontalSpacing(12)
        opts.setVerticalSpacing(8)
        self.lbl_kv = QLabel()
        opts.addWidget(self.lbl_kv, 0, 0)
        self.kv_combo = QComboBox()
        for bits in (16, 8, 4):
            self.kv_combo.addItem(f"{bits} bits", bits)
        opts.addWidget(self.kv_combo, 0, 1)
        self.lbl_port = QLabel()
        opts.addWidget(self.lbl_port, 0, 2)
        self.port_spin = QSpinBox()
        self.port_spin.setRange(1024, 65535)
        opts.addWidget(self.port_spin, 0, 3)
        self.chk_cpu = QCheckBox()
        self.chk_mtp = QCheckBox()
        opts.addWidget(self.chk_cpu, 0, 4)
        opts.addWidget(self.chk_mtp, 0, 5)
        self.chk_copy = QCheckBox()
        self.chk_verbose = QCheckBox()
        opts.addWidget(self.chk_copy, 1, 0, 1, 2)
        opts.addWidget(self.chk_verbose, 1, 2, 1, 2)
        self.cfg_hint = QLabel()
        self.cfg_hint.setStyleSheet(f"color: {GRAY};")
        self.cfg_hint.setToolTip(str(RUN_ENV))
        opts.addWidget(self.cfg_hint, 1, 4, 1, 2, Qt.AlignRight)
        opts.setColumnStretch(4, 1)
        root.addWidget(self.grp_opts)

        # Log
        self.log_group = QGroupBox()
        log_layout = QVBoxLayout(self.log_group)
        log_layout.setContentsMargins(8, 8, 8, 8)
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(2500)
        mono = QFont("monospace")
        mono.setStyleHint(QFont.Monospace)
        self.log.setFont(mono)
        log_layout.addWidget(self.log)
        root.addWidget(self.log_group, 1)

        self._load_state()
        self._set_status("status_stopped", GRAY)
        self.btn_stop.setEnabled(False)
        self._append_log(self.t("log_ready"))
        self._append_log(self.t("log_paths", state=STATE_FILE, run_env=RUN_ENV))
        self._append_log("\n")
        self._log_environment(self._env_info, auto_model=self._auto_model, auto_mmproj=self._auto_mmproj)

        self.btn_start.clicked.connect(self.start_server)
        self.btn_stop.clicked.connect(self.stop_server)
        self.btn_reset.clicked.connect(self.reset_defaults)
        self.btn_lang.clicked.connect(self.toggle_language)
        self.btn_model_browse.clicked.connect(lambda: self._browse_file(self.model_edit, "browse_model_title"))
        self.btn_mmproj_browse.clicked.connect(lambda: self._browse_file(self.mmproj_edit, "browse_mmproj_title"))
        self.btn_detect.clicked.connect(self._on_detect_clicked)
        self.family_combo.currentIndexChanged.connect(self._on_family_changed)
        self.model_edit.textChanged.connect(self._schedule_family_refresh)
        self.model_edit.editingFinished.connect(self._apply_family_ui)
        self.proc.readyReadStandardOutput.connect(self._on_output)
        self.proc.errorOccurred.connect(self._on_error)
        self.proc.finished.connect(self._on_finished)

    def t(self, key, **kwargs):
        text = TEXTS[self.lang][key]
        return text.format(**kwargs) if kwargs else text

    def _browse_file(self, edit, title_key):
        start_dir = ""
        current = edit.text().strip()
        if current and Path(current).parent.is_dir():
            start_dir = str(Path(current).parent)
        if not start_dir and edit is self.mmproj_edit:
            model = self.model_edit.text().strip()
            if model and Path(model).parent.is_dir():
                start_dir = str(Path(model).parent)
        if not start_dir:
            models = (self._env_info or {}).get("models") or []
            if models:
                start_dir = str(Path(str(models[0])).parent)
        if not start_dir or not Path(start_dir).is_dir():
            start_dir = str(Path.home())
        path, _ = QFileDialog.getOpenFileName(self, self.t(title_key), start_dir, self.t("file_filter"))
        if path:
            edit.setText(path)
            self._apply_family_ui()

    def _update_env_ui(self):
        env = self._env_info or {}
        flag = lambda ok: self.t("env_ok" if ok else "env_missing")
        models = env.get("models") or []
        text = self.t(
            "env_summary",
            lib=flag(bool(env.get("run_sh_ok") and env.get("lib_ok"))),
            server=flag(env.get("server_python") is not None),
            helper=flag(bool(env.get("helper"))),
            assets=flag(bool(env.get("assets"))),
            models=len(models),
        )
        self.env_label.setText(text)
        src_key = f"card_src_{env.get('card_source', 'none')}"
        lines = [
            f"{self.t('env_repo')}: {env.get('repo') or ROOT}",
            f"{self.t('env_run_sh')}: {env.get('run_sh') or RUN_SH} ({flag(bool(env.get('run_sh_ok')))})",
            f"{self.t('env_lib')}: {env.get('lib') or (ROOT / 'build' / 'libinkling.so')} ({flag(bool(env.get('lib_ok')))})",
            f"{self.t('env_server_python')}: {env.get('server_python') or (ROOT / 'server' / '.venv' / 'bin' / 'python')} ({flag(env.get('server_python') is not None)})",
            f"{self.t('env_helper')}: {env.get('helper') or self.t('env_missing')}",
            f"{self.t('env_assets')}: {env.get('assets') or self.t('env_missing')}",
            f"{self.t('env_card')}: {env.get('card') or '-'} ({self.t(src_key)})",
            f"{self.t('env_models')}: {len(models)}",
        ]
        for model in models[:10]:
            lines.append(f"  - {model}")
        self.env_label.setToolTip("\n".join(lines))
        critical_ok = bool(env.get("run_sh_ok") and env.get("lib_ok") and env.get("server_python") is not None)
        self.env_label.setStyleSheet(f"color: {GRAY if critical_ok else RED};")

    def _log_environment(self, env=None, auto_model=False, auto_mmproj="", log_models=True):
        env = env or self._env_info or {}
        flag = lambda ok: self.t("env_ok" if ok else "env_missing")
        card = env.get("card") or "-"
        src_key = f"card_src_{env.get('card_source', 'none')}"
        self._append_log(self.t(
            "log_detect_summary",
            card=card,
            card_src=self.t(src_key),
            lib=flag(bool(env.get("run_sh_ok") and env.get("lib_ok"))),
            srv=flag(env.get("server_python") is not None),
            helper=flag(bool(env.get("helper"))),
            assets=flag(bool(env.get("assets"))),
        ))
        if log_models:
            models = env.get("models") or []
            if models:
                self._append_log(self.t("log_detect_models", count=len(models)))
                for model in models[:5]:
                    self._append_log(self.t("log_detect_model_item", path=model))
            else:
                self._append_log(self.t("log_detect_none"))
        if auto_model:
            self._append_log(self.t("log_detect_auto", model=self.model_edit.text().strip()))
            if auto_mmproj:
                self._append_log(self.t("log_detect_auto_mmproj", mmproj=auto_mmproj))

    def _refresh_environment(self, apply_model=False, log=False):
        env = detect_environment()
        self._env_info = env
        if env.get("card"):
            idx = self.card_combo.findData(env["card"])
            if idx >= 0:
                self.card_combo.setCurrentIndex(idx)
        auto_model = False
        auto_mmproj = ""
        if apply_model:
            current = self.model_edit.text().strip()
            if (not current or not Path(current).is_file()) and env.get("models"):
                new_model = str(env["models"][0])
                self.model_edit.setText(new_model)
                auto_model = True
                mmproj = find_mmproj_for(new_model)
                if mmproj:
                    self.mmproj_edit.setText(mmproj)
                    auto_mmproj = mmproj
        self._update_env_ui()
        self._apply_family_ui()
        if log:
            self._log_environment(env, auto_model=auto_model, auto_mmproj=auto_mmproj)
        return env, auto_model, auto_mmproj

    def _on_detect_clicked(self):
        self._refresh_environment(apply_model=True, log=True)
        self._save_state()

    def _schedule_family_refresh(self, *_):
        self._family_timer.start()

    def _on_family_changed(self, *_):
        self._apply_family_ui()

    def _set_slider_enabled(self, key, enabled):
        info = self.sliders[key]
        for widget_key in ("name_label", "slider", "spin", "label"):
            if widget_key in info:
                info[widget_key].setEnabled(enabled)

    def _set_kv_for_family(self, family):
        combo = self.kv_combo
        if family == "mistral5":
            if combo.count() != 1 or combo.itemData(0) != 16:
                combo.blockSignals(True)
                combo.clear()
                combo.addItem("16 bits", 16)
                combo.setCurrentIndex(0)
                combo.blockSignals(False)
            combo.setEnabled(False)
            combo.setToolTip(self.t("kv_mistral_locked_tip"))
            return
        combo.setEnabled(True)
        combo.setToolTip("")
        current = combo.currentData()
        if combo.count() != 2 or combo.itemData(0) != 8 or combo.itemData(1) != 4:
            combo.blockSignals(True)
            combo.clear()
            combo.addItem("8 bits", 8)
            combo.addItem("4 bits", 4)
            if current not in (4, 8):
                current = 8
            idx = combo.findData(current)
            combo.setCurrentIndex(idx if idx >= 0 else 0)
            combo.blockSignals(False)
        elif current not in (4, 8):
            idx = combo.findData(8)
            combo.blockSignals(True)
            combo.setCurrentIndex(idx if idx >= 0 else 0)
            combo.blockSignals(False)

    def _apply_family_ui(self):
        model = self.model_edit.text().strip()
        family, arch = effective_family({
            "family": self.family_combo.currentData(),
            "model": model,
        })
        self._current_family = family
        if not model or not Path(model).is_file():
            detected = self.t("detected_missing")
        elif not arch:
            detected = self.t("detected_unknown_arch")
        else:
            detected = self.t("detected_arch", arch=arch, family=self.t(f"family_{family}"))
        self.detected_label.setText(detected)
        is_qwen = family == "qwen4"
        is_mistral = family == "mistral5"
        is_inkling = family == "inkling"
        self.mmproj_edit.setEnabled(is_qwen)
        self.btn_mmproj_browse.setEnabled(is_qwen)
        self.mmproj_edit.setToolTip(self.t("mmproj_tooltip" if is_qwen else "mmproj_disabled_tip"))
        self._set_kv_for_family(family)
        for key in ("host_gb", "slots", "bstage", "margin"):
            self._set_slider_enabled(key, is_qwen)
        self.chk_cpu.setEnabled(is_qwen or is_mistral)
        self.chk_cpu.setText(self.t("chk_cpu_mistral") if is_mistral else self.t("chk_cpu"))
        self.chk_mtp.setEnabled(not is_inkling)
        self._set_slider_enabled("mtp_k", not is_inkling)

    def _add_slider(self, grid, key, row, col, title_key, lo, hi, step, scale, suffix,
                    editable=False, snap=True, tip_key=None):
        name_label = QLabel()
        slider = QSlider(Qt.Horizontal)
        slider.setRange(lo, hi)
        slider.setSingleStep(step)
        slider.setPageStep(max(step, ((hi - lo) // 10 // step) * step or step))
        grid.addWidget(name_label, row, col)
        grid.addWidget(slider, row, col + 1)
        entry = {
            "slider": slider,
            "name_label": name_label,
            "title_key": title_key,
            "tip_key": tip_key,
            "step": step,
            "scale": scale,
            "suffix": suffix,
            "snap": snap,
        }
        if editable:
            spin = QSpinBox()
            spin.setRange(lo, hi)
            spin.setSingleStep(step)
            spin.setSuffix(suffix)
            spin.setKeyboardTracking(False)
            spin.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
            spin.setMinimumWidth(118)
            grid.addWidget(spin, row, col + 2)
            entry["spin"] = spin
        else:
            value_label = QLabel()
            value_label.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
            value_label.setMinimumWidth(88)
            grid.addWidget(value_label, row, col + 2)
            entry["label"] = value_label
        self.sliders[key] = entry

        def on_change(v, key=key):
            info = self.sliders[key]
            if info["snap"] and info["step"] > 0:
                snapped = int(round(v / info["step"]) * info["step"])
                snapped = max(lo, min(hi, snapped))
                if snapped != v:
                    info["slider"].blockSignals(True)
                    info["slider"].setValue(snapped)
                    info["slider"].blockSignals(False)
                    v = snapped
            if "spin" in info:
                spin = info["spin"]
                if spin.value() != v:
                    spin.blockSignals(True)
                    spin.setValue(v)
                    spin.blockSignals(False)
            else:
                real = v / info["scale"]
                if info["scale"] != 1:
                    info["label"].setText(f"{real:.1f}{info['suffix']}")
                else:
                    info["label"].setText(f"{v}{info['suffix']}")

        entry["update"] = on_change
        slider.valueChanged.connect(on_change)
        if editable:
            spin.valueChanged.connect(lambda v, key=key: self.sliders[key]["slider"].setValue(v))

    def _set_status(self, key, color, **kwargs):
        self._status_key = key
        self._status_color = color
        self._status_kwargs = kwargs
        self._render_status()

    def _render_status(self):
        text = self.t(self._status_key, **self._status_kwargs)
        self.status_label.setText(f'<span style="color:{self._status_color}; font-weight:bold;">●</span> {text}')

    def _retranslate(self):
        self.setWindowTitle(self.t("window_title"))
        self.btn_reset.setText(self.t("btn_reset"))
        self.btn_stop.setText(self.t("btn_stop"))
        self.btn_start.setText(self.t("btn_start"))
        self.btn_lang.setText(self.t("lang_button"))
        self.btn_lang.setToolTip(self.t("lang_tooltip"))
        self.grp_model.setTitle(self.t("group_model"))
        self.grp_env.setTitle(self.t("group_env"))
        self.grp_params.setTitle(self.t("group_params"))
        self.grp_opts.setTitle(self.t("group_options"))
        self.log_group.setTitle(self.t("group_log"))
        self.lbl_family.setText(self.t("family_label"))
        self.family_combo.setToolTip(self.t("family_tooltip"))
        for idx, (fid, key) in enumerate(FAMILY_KEYS):
            if idx < self.family_combo.count() and self.family_combo.itemData(idx) == fid:
                self.family_combo.setItemText(idx, self.t(key))
        self.lbl_model.setText(self.t("model_label"))
        self.lbl_mmproj.setText(self.t("mmproj_label"))
        self.lbl_quant.setText(self.t("quant_label"))
        self.quant_hint.setText(self.t("quant_hint"))
        self.btn_model_browse.setText(self.t("browse_button"))
        self.btn_mmproj_browse.setText(self.t("browse_button"))
        self.model_edit.setToolTip(self.t("model_tooltip"))
        self.mmproj_edit.setToolTip(self.t("mmproj_tooltip"))
        self.quant_combo.setToolTip(self.t("quant_tooltip"))
        self.lbl_kv.setText(self.t("kv_label"))
        self.lbl_port.setText(self.t("port_label"))
        self.chk_cpu.setText(self.t("chk_cpu"))
        self.chk_mtp.setText(self.t("chk_mtp"))
        self.chk_copy.setText(self.t("chk_copy"))
        self.chk_verbose.setText(self.t("chk_verbose"))
        self.cfg_hint.setText(self.t("config_hint", path=RUN_ENV))
        self.lbl_card.setText(self.t("card_label"))
        self.card_combo.setToolTip(self.t("card_tooltip"))
        self.btn_detect.setText(self.t("detect_button"))
        self.btn_detect.setToolTip(self.t("detect_tooltip"))
        for info in self.sliders.values():
            info["name_label"].setText(self.t(info["title_key"]))
            tip_key = info.get("tip_key")
            if tip_key:
                tip = self.t(tip_key)
                info["name_label"].setToolTip(tip)
                info["slider"].setToolTip(tip)
                if "spin" in info:
                    info["spin"].setToolTip(tip)
                else:
                    info["label"].setToolTip(tip)
        self._apply_family_ui()
        self._update_env_ui()
        self._render_status()

    def _append_log(self, text):
        cursor = self.log.textCursor()
        cursor.movePosition(QTextCursor.End)
        cursor.insertText(text)
        self.log.setTextCursor(cursor)
        self.log.ensureCursorVisible()

    def _load_state(self):
        state = dict(DEFAULTS)
        try:
            if STATE_FILE.exists():
                loaded = json.loads(STATE_FILE.read_text())
                if isinstance(loaded, dict):
                    for k in DEFAULTS:
                        if k in loaded:
                            state[k] = loaded[k]
        except (OSError, ValueError):
            pass
        env = detect_environment()
        self._env_info = env
        cards = env.get("cards") or []
        ids = {c["id"] for c in cards}
        card = str(state.get("card", "") or "")
        if not card or (ids and card not in ids):
            state["card"] = env.get("card") or (cards[0]["id"] if cards else "")
        auto_model = False
        auto_mmproj = ""
        model = str(state.get("model", "") or "")
        if (not model or not Path(model).is_file()) and env.get("models"):
            model = str(env["models"][0])
            state["model"] = model
            auto_model = True
            mmproj = find_mmproj_for(model)
            stored_mmproj = str(state.get("mmproj", "") or "")
            if mmproj and (not stored_mmproj or not Path(stored_mmproj).is_file()):
                state["mmproj"] = mmproj
                auto_mmproj = mmproj
        self._auto_model = auto_model
        self._auto_mmproj = auto_mmproj
        self._apply_state(state)

    def _apply_state(self, state):
        card = str(state.get("card", "") or "")
        if card and self.card_combo.findData(card) < 0:
            self.card_combo.addItem(card, card)
        card_idx = self.card_combo.findData(card)
        if card_idx < 0 and self.card_combo.count():
            card_idx = 0
        if card_idx >= 0:
            self.card_combo.setCurrentIndex(card_idx)
        fam_idx = self.family_combo.findData(str(state.get("family", "auto")))
        self.family_combo.setCurrentIndex(fam_idx if fam_idx >= 0 else 0)
        self.model_edit.setText(str(state.get("model", "") or ""))
        self.mmproj_edit.setText(str(state.get("mmproj", "") or ""))
        self.quant_combo.setCurrentText(str(state.get("quant_profile", "iq3xxs") or "iq3xxs"))
        for key, info in self.sliders.items():
            try:
                val = float(state.get(key, DEFAULTS[key]))
            except (TypeError, ValueError):
                val = float(DEFAULTS[key])
            raw = int(round(val * info["scale"]))
            slider = info["slider"]
            slider.blockSignals(True)
            slider.setValue(raw)
            slider.blockSignals(False)
            info["update"](slider.value())
        kv = int(state.get("kv_bits", DEFAULTS["kv_bits"]))
        idx = self.kv_combo.findData(kv)
        self.kv_combo.setCurrentIndex(idx if idx >= 0 else self.kv_combo.findData(DEFAULTS["kv_bits"]))
        try:
            self.port_spin.setValue(int(state.get("port", DEFAULTS["port"])))
        except (TypeError, ValueError):
            self.port_spin.setValue(DEFAULTS["port"])
        self.chk_cpu.setChecked(bool(state.get("cpu_iq", DEFAULTS["cpu_iq"])))
        self.chk_mtp.setChecked(bool(state.get("mtp", DEFAULTS["mtp"])))
        self.chk_copy.setChecked(bool(state.get("copy_spec", DEFAULTS["copy_spec"])))
        self.chk_verbose.setChecked(bool(state.get("verbose", DEFAULTS["verbose"])))
        self.lang = state.get("lang") if state.get("lang") in ("pt", "en") else "pt"
        self._retranslate()

    def collect_values(self):
        vals = {}
        vals["family"] = self.family_combo.currentData() or "auto"
        vals["card"] = self.card_combo.currentData() or ""
        vals["model"] = self.model_edit.text().strip()
        vals["mmproj"] = self.mmproj_edit.text().strip()
        quant = self.quant_combo.currentText().strip()
        vals["quant_profile"] = quant or DEFAULTS["quant_profile"]
        for key, info in self.sliders.items():
            if "spin" in info:
                info["spin"].interpretText()
                raw = info["spin"].value()
            else:
                raw = info["slider"].value()
            vals[key] = raw / info["scale"] if info["scale"] != 1 else raw
        vals["kv_bits"] = self.kv_combo.currentData()
        self.port_spin.interpretText()
        vals["port"] = self.port_spin.value()
        vals["cpu_iq"] = self.chk_cpu.isChecked()
        vals["mtp"] = self.chk_mtp.isChecked()
        vals["copy_spec"] = self.chk_copy.isChecked()
        vals["verbose"] = self.chk_verbose.isChecked()
        vals["lang"] = self.lang
        return vals

    def _save_state(self):
        try:
            CONF_DIR.mkdir(parents=True, exist_ok=True)
            STATE_FILE.write_text(json.dumps(self.collect_values(), indent=2, ensure_ascii=False) + "\n")
        except OSError:
            pass

    def toggle_language(self):
        self.lang = "en" if self.lang == "pt" else "pt"
        self._retranslate()
        if self._log_is_pristine:
            self.log.clear()
            self._append_log(self.t("log_ready"))
            self._append_log(self.t("log_paths", state=STATE_FILE, run_env=RUN_ENV))
            self._append_log("\n")
            self._log_environment(self._env_info, auto_model=self._auto_model, auto_mmproj=self._auto_mmproj)
        self._save_state()

    def reset_defaults(self):
        state = dict(DEFAULTS)
        state["lang"] = self.lang
        env = detect_environment()
        self._env_info = env
        if env.get("card"):
            state["card"] = env["card"]
        else:
            state["card"] = self.card_combo.currentData() or ""
        current_model = self.model_edit.text().strip()
        if current_model and Path(current_model).is_file():
            state["model"] = current_model
            state["mmproj"] = self.mmproj_edit.text().strip()
        elif env.get("models"):
            state["model"] = str(env["models"][0])
            state["mmproj"] = find_mmproj_for(state["model"]) or ""
        self._auto_model = False
        self._auto_mmproj = ""
        self._apply_state(state)

    def _set_controls_enabled(self, enabled):
        self.grp_model.setEnabled(enabled)
        self.grp_env.setEnabled(enabled)
        self.grp_params.setEnabled(enabled)
        self.grp_opts.setEnabled(enabled)
        self.btn_reset.setEnabled(enabled)

    def start_server(self):
        if self.proc.state() != QProcess.NotRunning:
            return
        vals = self.collect_values()
        if not RUN_SH.is_file():
            self._set_status("status_config_incomplete", RED)
            self._append_log(self.t("log_run_sh_missing", path=RUN_SH))
            return
        lib_path = ROOT / "build" / "libinkling.so"
        if not lib_path.is_file():
            self._set_status("status_config_incomplete", RED)
            self._append_log(self.t("log_lib_missing", path=lib_path))
            return
        if find_server_python() is None:
            self._set_status("status_config_incomplete", RED)
            self._append_log(self.t(
                "log_server_env_missing",
                path=ROOT / "server" / ".venv" / "bin" / "python",
            ))
            return
        model = vals["model"]
        if not model or not Path(model).is_file():
            self._set_status("status_model_missing", RED)
            self._append_log(self.t("log_model_missing", path=model or "—"))
            return
        family, arch = effective_family(vals)
        is_qwen = family == "qwen4"
        mmproj = vals["mmproj"]
        if is_qwen and mmproj and not Path(mmproj).is_file():
            self._set_status("status_mmproj_missing", RED)
            self._append_log(self.t("log_mmproj_missing", path=mmproj))
            return
        helper = find_helper()
        if is_qwen and mmproj and helper is None:
            self._set_status("status_helper_missing", RED)
            self._append_log(self.t("log_helper_missing", build=ROOT / "build"))
            return
        if family == "inkling" and find_assets() is None:
            self._set_status("status_assets_missing", RED)
            self._append_log(self.t("log_assets_missing"))
            return
        self._save_state()
        try:
            CONF_DIR.mkdir(parents=True, exist_ok=True)
            RUN_ENV.write_text(build_env(vals, helper))
        except OSError as e:
            self._set_status("status_write_error", RED)
            self._append_log(self.t("log_write_error", path=RUN_ENV, err=e))
            return

        self.log.clear()
        self._log_is_pristine = False
        self._out_buf = ""
        self._stop_requested = False
        self._set_status("status_loading", ORANGE)
        self._set_controls_enabled(False)
        self.btn_start.setEnabled(False)
        self.btn_stop.setEnabled(True)

        env = QProcessEnvironment.systemEnvironment()
        env.insert("ARCANGEL_CONFIG", str(RUN_ENV))
        if helper is not None:
            env.insert("ARCANGEL_VISION_HELPER", str(helper))
        self.proc.setProcessEnvironment(env)
        self.proc.setWorkingDirectory(str(ROOT))
        uses_vision = is_qwen and bool(mmproj)
        helper_txt = str(helper) if (uses_vision and helper is not None) else self.t("none")
        self._append_log(self.t("log_starting", run_env=RUN_ENV, helper=helper_txt))
        self._append_log(self.t(
            "log_family",
            family=self.t(f"family_{family}"),
            arch=arch or self.t("arch_unknown"),
        ))
        if is_qwen:
            mmproj_txt = mmproj or self.t("none")
        else:
            mmproj_txt = self.t("not_applicable")
        self._append_log(self.t(
            "log_model",
            model=vals["model"],
            mmproj=mmproj_txt,
            quant=vals["quant_profile"],
        ))
        cpu_txt = self.t("on") if vals["cpu_iq"] else self.t("off")
        mtp_txt = self.t("on") if vals["mtp"] else self.t("off")
        self._append_log(self.t(
            "log_params",
            port=vals["port"],
            ctx=int(vals["ctx"]),
            chunk=int(vals["chunk"]),
            cpu=cpu_txt,
            mtp=mtp_txt,
        ))
        self._append_log(self.t("log_command", run_sh=RUN_SH))
        self.proc.start("bash", [str(RUN_SH)])

    def stop_server(self):
        if self.proc.state() == QProcess.NotRunning:
            return
        self._stop_requested = True
        self._set_status("status_stopping", ORANGE)
        self.btn_stop.setEnabled(False)
        self.proc.terminate()
        QTimer.singleShot(5000, self._force_kill)

    def _force_kill(self):
        if self.proc.state() != QProcess.NotRunning:
            self._append_log(self.t("log_force_kill"))
            self.proc.kill()

    def _on_output(self):
        data = self.proc.readAllStandardOutput()
        text = bytes(data).decode("utf-8", "replace") if not isinstance(data, bytes) else data.decode("utf-8", "replace")
        self._out_buf += text
        while "\n" in self._out_buf:
            line, self._out_buf = self._out_buf.split("\n", 1)
            self._handle_line(line.rstrip("\r"))

    def _handle_line(self, line):
        self._append_log(line + "\n")
        m = re.search(r"listening on (http://\S+)", line)
        if m:
            self._set_status("status_listening", GREEN, url=m.group(1))
        elif "engine ready in" in line:
            self._set_status("status_starting_api", ORANGE)
        elif "cache misses computed on the CPU" in line:
            self._append_log(self.t("log_cpu_path"))

    def _on_error(self, err):
        if err == QProcess.FailedToStart:
            self._set_status("status_start_failed", RED)
            self._append_log(self.t("log_start_failed", err=self.proc.errorString()))

    def _on_finished(self, code, status):
        if self._out_buf:
            self._append_log(self._out_buf + "\n")
            self._out_buf = ""
        self._set_controls_enabled(True)
        self.btn_start.setEnabled(True)
        self.btn_stop.setEnabled(False)
        if self._stop_requested:
            self._append_log(self.t("log_server_stopped"))
            self._set_status("status_stopped", GRAY)
        elif code == 0:
            self._append_log(self.t("log_server_exited"))
            self._set_status("status_stopped", GRAY)
        else:
            self._append_log(self.t("log_server_error", code=code))
            self._set_status("status_error_code", RED, code=code)
        self._stop_requested = False

    def closeEvent(self, event):
        self._save_state()
        if self.proc.state() != QProcess.NotRunning:
            self._stop_requested = True
            self.proc.terminate()
            if not self.proc.waitForFinished(5000):
                self.proc.kill()
                self.proc.waitForFinished(1000)
        event.accept()


def main():
    if "--print-env" in sys.argv[1:]:
        state = dict(DEFAULTS)
        try:
            if STATE_FILE.exists():
                loaded = json.loads(STATE_FILE.read_text())
                if isinstance(loaded, dict):
                    for k in DEFAULTS:
                        if k in loaded:
                            state[k] = loaded[k]
        except (OSError, ValueError):
            pass
        env = detect_environment()
        if not state.get("card"):
            state["card"] = env.get("card", "")
        model = str(state.get("model", "") or "")
        if (not model or not Path(model).is_file()) and env.get("models"):
            model = str(env["models"][0])
            state["model"] = model
            state["mmproj"] = find_mmproj_for(model) or ""
        helper = env.get("helper") or find_helper()
        print(build_env(state, helper), end="")
        return 0
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    icon = launcher_icon()
    if not icon.isNull():
        app.setWindowIcon(icon)
    win = LauncherWindow()
    win.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
