"""FTS memory configuration."""

import json
import os
import pathlib


DEFAULT_DIMENSIONS = 1024
DEFAULT_NUM_REGIONS = 32
SUPERPOSITION_THRESHOLD = (
    500  # max glyphs per region before recommending cleanup
)
DECAY_TIME_WINDOW_DAYS = 30  # half-life for temporal decay
MAX_CONTENT_LENGTH = (
    8192  # max characters per fact (env: FTS_MEM_MAX_CONTENT)
)


class MemoryConfig:
    """Configuration for FTS memory."""

    def __init__(
        self,
        dimensions: int | None = None,
        num_regions: int | None = None,
        db_path: str | None = None,
        openai_base_url: str | None = None,
        openai_api_key: str | None = None,
        openai_model: str | None = None,
    ):
        self.dimensions = dimensions or DEFAULT_DIMENSIONS
        self.num_regions = num_regions or DEFAULT_NUM_REGIONS
        # Accept both FTS_MEM_DB and legacy HOLO_MEM_DB for backward compat
        self.db_path = db_path or os.environ.get("FTS_MEM_DB") or os.environ.get(
            "HOLO_MEM_DB"
        ) or os.path.join(os.path.expanduser("~"), ".fts_mem", "memory.db")
        self.openai_base_url = openai_base_url or os.environ.get(
            "OPENAI_BASE_URL"
        )
        # Accept both FTS_MEM_MAX_CONTENT and HOLO_MEM_MAX_CONTENT
        self.max_content = int(
            os.environ.get("FTS_MEM_MAX_CONTENT") or os.environ.get(
                "HOLO_MEM_MAX_CONTENT", str(MAX_CONTENT_LENGTH)
            )
        )
        self.openai_api_key = openai_api_key or os.environ.get(
            "OPENAI_API_KEY"
        )
        self.openai_model = openai_model or os.environ.get(
            "OPENAI_MODEL", "gpt-4o-mini"
        )

    @property
    def has_llm(self) -> bool:
        return bool(self.openai_base_url and self.openai_api_key)


_config = None  # module-level singleton cache


def get_config(
    dimensions=None,
    num_regions=None,
    db_path=None,
    openai_base_url=None,
    openai_api_key=None,
    openai_model=None,
):
    """Return cached config; first call creates it from env vars."""
    global _config
    if _config is not None:
        return _config
    c = MemoryConfig(
        dimensions=dimensions,
        num_regions=num_regions,
        db_path=db_path,
        openai_base_url=openai_base_url,
        openai_api_key=openai_api_key,
        openai_model=openai_model,
    )
    _config = c
    return c


def clear_config():
    """Reset singleton (useful for tests)."""
    global _config
    _config = None


_FTS_MEM_CONFIG_DIR = ".fts_mem"
_FTS_MEM_CONFIG_FILE = "config.json"

# Legacy aliases for backward compat
_HOLO_MEM_CONFIG_DIR = _FTS_MEM_CONFIG_DIR
_HOLO_MEM_CONFIG_FILE = _FTS_MEM_CONFIG_FILE


def detect_region(cwd: str | None = None) -> str:
    """Auto-detect the region (project namespace) for the current context.

    Resolution order:
    1. FTS_MEM_REGION / HOLO_MEM_REGION environment variable
    2. .fts_mem/config.json "region" field (walks up from cwd)
    3. Basename of the working directory
    4. "default"
    """
    env_region = os.environ.get("FTS_MEM_REGION") or os.environ.get(
        "HOLO_MEM_REGION"
    )
    if env_region:
        return env_region

    start = pathlib.Path(cwd or os.getcwd()).resolve()

    for ancestor in [start] + list(start.parents):
        config_path = ancestor / _FTS_MEM_CONFIG_DIR / _FTS_MEM_CONFIG_FILE
        if config_path.is_file():
            try:
                with open(config_path) as f:
                    cfg = json.load(f)
                region = cfg.get("region")
                if region:
                    return str(region)
            except (json.JSONDecodeError, OSError):
                continue

    return start.name or "default"


def write_project_config(region: str, cwd: str | None = None) -> pathlib.Path:
    """Create .fts_mem/config.json with the given region name.

    Returns the path to the created config file.
    """
    start = pathlib.Path(cwd or os.getcwd()).resolve()
    config_dir = start / _FTS_MEM_CONFIG_DIR
    config_dir.mkdir(exist_ok=True)
    config_path = config_dir / _FTS_MEM_CONFIG_FILE

    if config_path.is_file():
        with open(config_path) as f:
            cfg = json.load(f)
        cfg["region"] = region
    else:
        cfg = {"region": region}

    with open(config_path, "w") as f:
        json.dump(cfg, f, indent=2)
        f.write("\n")

    return config_path
