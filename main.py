from dataclasses import dataclass
from pathlib import Path
from statistics import mean, stdev
import math

try:
    from transformers import AutoTokenizer
except ImportError:
    AutoTokenizer = None

try:
    from tokenizers import Tokenizer as FastTokenizer
except ImportError:
    FastTokenizer = None


@dataclass
class UnitSample:
    unit_id: str
    kind: str  # "back" ou "front"
    bundle_files: list[Path]
    estimated_existing_test_chars: int = 1600
    estimated_migrated_code_chars: int = 2400
    estimated_target_test_chars: int = 1800


@dataclass
class PricingConfig:
    provider_name: str
    input_price_per_1m: float
    output_price_per_1m: float
    cached_input_price_per_1m: float | None = None
    cache_hit_ratio: float = 0.0


@dataclass
class MigrationEstimateConfig:
    tokenizer_model_id: str
    local_tokenizer_json: Path | None
    system_prompt: str
    src_lang: str
    tgt_lang: str
    target_rules: str
    path_tests: str
    path_doc: str
    max_retries: int = 3
    retry_factor_k: float = 1.25
    output_token_ratio: float = 0.50
    mcp_overhead_factor: float = 1.15
    chars_per_token_fallback: float = 3.7


class TokenCounter:
    def __init__(self, cfg: MigrationEstimateConfig) -> None:
        self.cfg = cfg
        self.mode = "fallback"
        self._hf_tok = None
        self._fast_tok = None

        if cfg.local_tokenizer_json and cfg.local_tokenizer_json.exists() and FastTokenizer is not None:
            self._fast_tok = FastTokenizer.from_file(str(cfg.local_tokenizer_json))
            self.mode = f"local_json ({cfg.local_tokenizer_json.name})"
        elif AutoTokenizer is not None:
            try:
                self._hf_tok = AutoTokenizer.from_pretrained(
                    cfg.tokenizer_model_id, trust_remote_code=True
                )
                self.mode = f"hf:{cfg.tokenizer_model_id}"
            except Exception as exc:
                print(f"[Avertissement] Impossible de charger '{cfg.tokenizer_model_id}' ({exc}). Repli sur estimation.")

    def count(self, text: str) -> int:
        if self._fast_tok is not None:
            return len(self._fast_tok.encode(text).ids)
        if self._hf_tok is not None:
            return len(self._hf_tok.encode(text))
        return math.ceil(len(text) / self.cfg.chars_per_token_fallback)


def realistic_filler(target_chars: int, seed_snippet: str) -> str:
    base = (seed_snippet + "\n") * ((target_chars // max(1, len(seed_snippet))) + 2)
    return base[:target_chars]


def read_bundle(files: list[Path]) -> str:
    parts: list[str] = []
    for path in files:
        if not path.exists() or not path.is_file():
            raise FileNotFoundError(f"Fichier introuvable ou invalide : {path}")
        content = path.read_text(encoding="utf-8")
        parts.append(f"--- FILE: {path} ---\n{content}")
    return "\n\n".join(parts)


def build_step_prompts(sample: UnitSample, cfg: MigrationEstimateConfig) -> dict[str, str]:
    bundle_text = read_bundle(sample.bundle_files)
    branch_name = f"feature/{sample.unit_id}-tests"

    mock_existing_tests = realistic_filler(
        sample.estimated_existing_test_chars,
        "def test_endpoint_nominal(): assert response.status_code == 200",
    )
    mock_migrated_code = realistic_filler(
        sample.estimated_migrated_code_chars,
        "#[Route('/api/jobs', methods: ['GET'])] public function list(): JsonResponse {}",
    )
    mock_target_tests = realistic_filler(
        sample.estimated_target_test_chars,
        "public function testEndpointNominal(): void { $this->assertResponseIsSuccessful(); }",
    )

    strict_scope = (
        "Lis UNIQUEMENT les fichiers listés explicitement et les fichiers générés pour cette feature. "
        "N'explore pas tout le dépôt ni les dossiers de dépendances/build."
    )

    step_1 = (
        f"Étape 1 - Sur SRC_REPO, crée la branche '{branch_name}' en draft. "
        f"À partir de ces fichiers en {cfg.src_lang}, génère les tests, exécute-les "
        f"(max {cfg.max_retries} retries), commit et push.\n{strict_scope}\n\n{bundle_text}"
    )
    step_2 = (
        f"Étape 2 - Positionne-toi sur '{branch_name}' pour lire les fichiers sources et tests, "
        f"puis migre vers {cfg.tgt_lang} selon ces règles : {cfg.target_rules}.\n{strict_scope}\n\n"
        f"{bundle_text}\n\n{mock_existing_tests}"
    )
    step_3 = (
        f"Étape 3 - Génère les tests dans '{cfg.path_tests}', exécute-les (max {cfg.max_retries} retries) "
        f"et rédige la doc README dans '{cfg.path_doc}'.\n{strict_scope}\n\n"
        f"{mock_migrated_code}\n\n{mock_target_tests}"
    )

    return {
        "step_1_tests_src": f"{cfg.system_prompt}\n\n{step_1}",
        "step_2_migrate_tgt": f"{cfg.system_prompt}\n\n{step_2}",
        "step_3_tests_doc_tgt": f"{cfg.system_prompt}\n\n{step_3}",
    }


def measure_samples(
    samples: list[UnitSample], cfg: MigrationEstimateConfig, counter: TokenCounter
) -> dict[str, dict[str, float]]:
    grouped: dict[str, list[int]] = {}
    for sample in samples:
        step_prompts = build_step_prompts(sample, cfg)
        per_step = {k: counter.count(v) for k, v in step_prompts.items()}
        total_in = sum(per_step.values())
        grouped.setdefault(sample.kind, []).append(total_in)
        print(
            f"[{sample.kind}] {sample.unit_id} -> total entrée: {total_in:,} tokens "
            f"(e1={per_step['step_1_tests_src']:,}, "
            f"e2={per_step['step_2_migrate_tgt']:,}, "
            f"e3={per_step['step_3_tests_doc_tgt']:,})"
        )

    summary: dict[str, dict[str, float]] = {}
    for kind, values in grouped.items():
        summary[kind] = {
            "count": float(len(values)),
            "mean_in": mean(values),
            "std_in": stdev(values) if len(values) > 1 else 0.0,
            "min_in": float(min(values)),
            "max_in": float(max(values)),
        }
    return summary


def resolve_feature_counts(
    total_features: int | None,
    n_back: int | None = None,
    n_front: int | None = None,
    front_share: float = 0.0,
) -> tuple[int, int]:
    """
    Permet de passer soit :
    - `total_features` (réparti via `front_share`, ex. 0.0 = 100% back, 0.3 = 30% front / 70% back)
    - soit `n_back` et/ou `n_front` explicitement.
    """
    if total_features is not None:
        if total_features < 0:
            raise ValueError("total_features doit être >= 0")
        resolved_front = round(total_features * front_share) if n_front is None else n_front
        resolved_back = (total_features - resolved_front) if n_back is None else n_back
        return max(0, resolved_back), max(0, resolved_front)

    return max(0, n_back or 0), max(0, n_front or 0)


def estimate_project(
    avg_back_in: float,
    avg_front_in: float,
    n_back: int,
    n_front: int,
    retry_k: float,
    bundle_mult: float,
    cfg: MigrationEstimateConfig,
    pricing: PricingConfig,
) -> dict[str, float]:
    raw_input = ((n_back * avg_back_in) + (n_front * avg_front_in)) * bundle_mult
    adjusted_input = raw_input * retry_k * cfg.mcp_overhead_factor
    estimated_output = adjusted_input * cfg.output_token_ratio

    cached_tokens = adjusted_input * pricing.cache_hit_ratio
    uncached_tokens = adjusted_input - cached_tokens

    if pricing.cached_input_price_per_1m is not None:
        input_cost = (
            (uncached_tokens / 1_000_000) * pricing.input_price_per_1m
            + (cached_tokens / 1_000_000) * pricing.cached_input_price_per_1m
        )
    else:
        input_cost = (adjusted_input / 1_000_000) * pricing.input_price_per_1m

    output_cost = (estimated_output / 1_000_000) * pricing.output_price_per_1m

    return {
        "raw_input_tokens": raw_input,
        "input_tokens": adjusted_input,
        "output_tokens": estimated_output,
        "total_tokens": adjusted_input + estimated_output,
        "input_cost": input_cost,
        "output_cost": output_cost,
        "total_cost": input_cost + output_cost,
    }


def prompt_int(label: str, default: int) -> int:
    raw = input(f"{label} [défaut={default}] : ").strip()
    if not raw:
        return default
    return max(0, int(raw))


if __name__ == "__main__":
    cfg = MigrationEstimateConfig(
        tokenizer_model_id="Qwen/Qwen3.8-27B",
        local_tokenizer_json=None,
        system_prompt="Tu es un ingénieur logiciel senior. Sois précis, concis et respecte les conventions.",
        src_lang="Python 3.12 (FastAPI / SQLAlchemy)",
        tgt_lang="PHP 8.5 / Symfony 7.4",
        target_rules="Architecture propre/hexagonale, typage strict, DTOs, tests PHPUnit.",
        path_tests="tests/",
        path_doc="docs/migration/",
        max_retries=3,
        retry_factor_k=1.25,
        output_token_ratio=0.50,
        mcp_overhead_factor=1.15,
    )

    counter = TokenCounter(cfg)
    print(f"Mode comptage : {counter.mode}")

    base_dir = Path(".")
    samples = [
        UnitSample(
            unit_id="argos-jobs",
            kind="back",
            bundle_files=[
                base_dir / "estimation_files/job.py",
                base_dir / "estimation_files/jobs_router.py",
                base_dir / "estimation_files/jobs.py",
            ],
        ),
    ]

    print("\n--- Mesure sur l'échantillon Argos ---")
    stats = measure_samples(samples, cfg, counter)
    avg_back_in = stats.get("back", {}).get("mean_in", 0.0)
    avg_front_in = stats.get("front", {}).get("mean_in", 0.0)

    # Saisie interactive du nombre de fonctionnalités (ou laisse vide pour utiliser la valeur par défaut)
    total_features = prompt_int("Nombre total de fonctionnalités à migrer", 40)
    n_back, n_front = resolve_feature_counts(
        total_features=total_features,
        front_share=0.0,  # passe à ex. 0.25 si tu veux répartir 25% front / 75% back
    )

    pricing = PricingConfig(
        provider_name="Provider pay-as-you-go",
        input_price_per_1m=0.50,
        output_price_per_1m=1.50,
        cached_input_price_per_1m=0.10,
        cache_hit_ratio=0.25,
    )

    scenarios = {
        "Bas":   {"retry_k": 1.10, "bundle_mult": 0.85},
        "Moyen": {"retry_k": 1.25, "bundle_mult": 1.00},
        "Haut":  {"retry_k": 1.50, "bundle_mult": 1.30},
    }

    print(f"\n--- Projection projet ({n_back} back, {n_front} front / {total_features} features) - {pricing.provider_name} ---")
    for name, params in scenarios.items():
        res = estimate_project(
            avg_back_in=avg_back_in,
            avg_front_in=avg_front_in,
            n_back=n_back,
            n_front=n_front,
            retry_k=params["retry_k"],
            bundle_mult=params["bundle_mult"],
            cfg=cfg,
            pricing=pricing,
        )
        print(
            f"{name:5s} | in: {res['input_tokens']:9,.0f} | out: {res['output_tokens']:8,.0f} | "
            f"total: {res['total_tokens']:9,.0f} | coût: {res['total_cost']:.2f} "
            f"(in={res['input_cost']:.2f}, out={res['output_cost']:.2f})"
        )