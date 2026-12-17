"""Policy de routage OCR — encode les forces mesurées du panel (benchmark figé).

Principe : décider le moteur le moins coûteux qui suffit, en cascade.
1. Signaux structurels gratuits d'abord (couche texte PDF -> extraction directe).
2. Hint explicite de l'appelant (le signal le plus fiable, gratuit).
3. Défaut : RapidOCR (CPU gratuit) ; escalade API à l'exécution si la confiance
   mesurée par le moteur CPU est faible (détecte manuscrit/complexité non typés).

Aucun appel ML pour la décision elle-même : le routage est quasi gratuit.

Contraintes (2026-12-17) :
- Aucun déploiement de modèle nécessitant un GPU (LightOnOCR, GLM-OCR,
  Unlimited-OCR-2 exclus du runtime).
- Pas de docling dans l'API (écarté pour l'immédiat ; le dashboard ocr-decision
  le conserve comme référence de mesure).

Forces : dataset « OCR-TO SEND », ground truth figé — voir ~/work/ocr-decision
et ~/work/api-ocr/eval/results/comparison_report.md. Les valeurs manuscrites
des moteurs gateway sont extrapolées (aucun moteur manuscrit mesuré hors GPU).
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class Engine(str, Enum):
    PDF_TEXT = "pdf-text"             # couche texte PDF, gratuit, exact
    RAPIDOCR = "rapidocr"             # CPU local (ONNX), gratuit
    GATEWAY_VISION = "ai-vision"      # gateway existante (api-llm-custom)
    GATEWAY_THINKING = "ai-thinking"  # gateway existante, meilleure qualité


class DocType(str, Enum):
    NATIVE_PDF = "native-pdf"        # PDF avec couche texte
    SCANNED_PDF = "scanned-pdf"      # PDF sans couche texte
    PRINTED_IMAGE = "printed-image"  # image texte imprimé
    TABLE = "table"                  # tableau
    FORM = "form"                    # formulaire
    HANDWRITING = "handwriting"      # écriture manuscrite
    CHECKBOX = "checkbox"            # cases à cocher
    WHITEBOARD = "whiteboard"        # tableau blanc / photo
    UNKNOWN = "unknown"


# Force mesurée par moteur (0-1) sur chaque critère du benchmark.
STRENGTHS: dict[Engine, dict[str, float]] = {
    Engine.PDF_TEXT:        {"native_pdf": 1.00},
    Engine.RAPIDOCR:        {"printed_image": 0.90, "table": 1.00, "form": 0.64,
                             "checkbox": 0.00, "scanned_pdf": 0.85},
    Engine.GATEWAY_VISION:  {"printed_image": 0.98, "table": 0.95, "form": 0.66,
                             "checkbox": 0.55, "whiteboard": 0.96, "scanned_pdf": 0.89},
    Engine.GATEWAY_THINKING: {"printed_image": 0.99, "table": 0.92, "form": 0.64,
                              "checkbox": 0.80, "whiteboard": 0.71, "scanned_pdf": 0.90},
}

# Coût relatif (latence relative ; 1 = le moins cher). Pour la pondération.
COST: dict[Engine, float] = {
    Engine.PDF_TEXT: 0.01,
    Engine.RAPIDOCR: 0.10,
    Engine.GATEWAY_VISION: 0.40,
    Engine.GATEWAY_THINKING: 0.60,
}

# Types où RapidOCR est mesurablement faible (form 64 %, cases 0 %) :
# pas de sonde CPU, routage direct gateway.
FRAGILE_FOR_RAPIDOCR = {DocType.FORM, DocType.CHECKBOX, DocType.HANDWRITING,
                        DocType.WHITEBOARD}

# Mapping hint -> moteur (qualité mesurée d'abord, coût ensuite).
HINT_ROUTE: dict[DocType, Engine] = {
    DocType.NATIVE_PDF: Engine.PDF_TEXT,
    DocType.SCANNED_PDF: Engine.RAPIDOCR,       # sonde CPU puis escalade possible
    DocType.PRINTED_IMAGE: Engine.RAPIDOCR,
    DocType.TABLE: Engine.RAPIDOCR,             # 100 % réf/montants mesurés
    DocType.FORM: Engine.GATEWAY_VISION,        # 66 % vs 64 % CPU, plus rapide que thinking
    DocType.HANDWRITING: Engine.GATEWAY_THINKING,  # meilleur qualité disponible sans GPU
    DocType.CHECKBOX: Engine.GATEWAY_THINKING,     # 80 % vs 55 % vision
    DocType.WHITEBOARD: Engine.GATEWAY_VISION,     # couverture 96 %, plus rapide
    DocType.UNKNOWN: Engine.RAPIDOCR,
}


@dataclass
class Decision:
    engine: Engine
    doc_type: DocType
    confidence: float          # 0-1, confiance dans le routage (pas dans l'OCR)
    reason: str                # justification lisible
    probe: bool = False        # True : décision révisable à l'exécution (escalade)


@dataclass
class DocFeatures:
    """Signaux observables sur le document, sans inférence coûteuse."""
    is_pdf: bool = False
    pdf_has_text_layer: bool = False
    pdf_text_chars: int = 0
    page_count: int = 1
    hint: DocType | None = None   # hint explicite de l'appelant
    quality: str = "balanced"     # fast | balanced | best


def decide(f: DocFeatures) -> Decision:
    """Renvoie la décision de routage. Pur, déterministe, sans I/O."""
    # 0) Hint explicite de l'appelant : le signal le plus fiable, gratuit.
    if f.hint is not None:
        engine = HINT_ROUTE[f.hint]
        probe = engine == Engine.RAPIDOCR
        return Decision(engine, f.hint, 0.95,
                        f"type demandé explicitement ({f.hint.value})", probe=probe)

    # 1) Signal structurel gratuit : PDF avec couche texte -> extraction directe.
    if f.is_pdf and f.pdf_has_text_layer and f.pdf_text_chars > 50:
        return Decision(Engine.PDF_TEXT, DocType.NATIVE_PDF, 0.99,
                        "PDF avec couche texte : extraction directe, aucun OCR nécessaire")

    # 2) PDF scanné : sonde CPU gratuite, escalade API si confiance faible.
    if f.is_pdf:
        return Decision(Engine.RAPIDOCR, DocType.SCANNED_PDF, 0.60,
                        "PDF scanné (pas de couche texte) : OCR CPU, escalade API si confiance faible",
                        probe=True)

    # 3) Image non typée : sonde CPU la moins chère, escalade si faible confiance.
    return Decision(Engine.RAPIDOCR, DocType.UNKNOWN, 0.50,
                    "image non typée : OCR CPU le moins coûteux, escalade API si confiance faible",
                    probe=True)


def best_engine_for(t: DocType, quality: str = "balanced") -> Engine:
    """Point d'entrée simple : quel moteur pour un type de document connu."""
    if quality == "fast":
        # Le moins cher qui reste acceptable ; gateway seulement si CPU trop faible.
        return Engine.RAPIDOCR if t not in FRAGILE_FOR_RAPIDOCR else Engine.GATEWAY_VISION
    if quality == "best":
        return Engine.GATEWAY_THINKING if t not in (DocType.NATIVE_PDF,) else Engine.PDF_TEXT
    return HINT_ROUTE.get(t, Engine.RAPIDOCR)
