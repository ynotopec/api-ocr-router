"""Policy de routage OCR — encode les forces mesurées du panel (benchmark figé).

Principe : décider le moteur le moins coûteux qui suffit, en cascade.
1. Hint explicite, si fourni.
2. Sinon, extraction directe si le PDF contient plus de 50 caractères.
3. Défaut : RapidOCR (CPU gratuit) ; escalade API à l'exécution selon la structure et la confiance.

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

import re
import unicodedata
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


# Panel : F1 imprimé/PDF, rappel des références et membres, couverture photo.
# checkbox = consigne générique ; checkbox_targeted = consigne ciblée.
# Les mesures PDF du panel portent sur trois pages rendues, pas le PDF natif.
STRENGTHS: dict[Engine, dict[str, float]] = {
    Engine.PDF_TEXT: {"native_pdf": 1.00},
    Engine.RAPIDOCR: {"printed_image": .961, "table": 1., "form": .636,
                      "checkbox": 0., "whiteboard": .585, "scanned_pdf": .909},
    Engine.GATEWAY_VISION: {"printed_image": .986, "table": .95, "form": .66,
                            "checkbox": 0., "checkbox_targeted": .55,
                            "whiteboard": .96, "scanned_pdf": .89},
    Engine.GATEWAY_THINKING: {"printed_image": .978, "table": .92, "form": .64,
                              "checkbox": .09, "checkbox_targeted": .80,
                              "whiteboard": .95, "scanned_pdf": .90},
}

# Coût relatif par appel, sans unité monétaire.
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
    DocType.CHECKBOX: Engine.GATEWAY_THINKING,     # 9 % vs 0 % vision (prompt générique)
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
        engine = best_engine_for(f.hint, f.quality)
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
    engine = HINT_ROUTE[t]
    if quality == "fast" and engine == Engine.GATEWAY_THINKING:
        return Engine.GATEWAY_VISION
    return engine


SEUIL_ESCALADE = 0.75


def refine(initial: Decision, text: str, confidence: float | None,
           color_fraction: float, quality: str) -> Decision:
    """Deuxième décision pure. Scores de routage heuristiques, non calibrés."""
    if not initial.probe:
        return initial
    if initial.doc_type in (DocType.UNKNOWN, DocType.SCANNED_PDF):
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        clean = unicodedata.normalize('NFKD', text.lower()).encode('ascii', 'ignore').decode()
        tokens = set(re.findall(r'[a-z]+', clean))
        def route(kind, why):
            return Decision(best_engine_for(kind, quality), kind, 0.8, why)

        postal = re.search(r'la\s*poste|recommande|recorded delivery', clean)
        refusal = re.search(r'unclaimed|refus[eé]|inconnu|non reclame|illegible|inaccessible', clean)
        if (len(re.findall(r'☑|☒|☐|\[[ xX]?\]', text)) >= 2 or
                (postal and refusal and confidence is not None and confidence < 0.95)):
            return route(DocType.CHECKBOX, 'Cases multiples ou motifs de retour postal sur scan bruité')
        fields = tokens & {'nom','prenom','adresse','profession','nationalite','fonction','naissance','telephone'}
        roles = tokens & {'president','presidente','secretaire','tresorier','tresoriere'}
        if len(fields) >= 4 or (len(roles) >= 3 and sum(':' in l for l in lines) >= 3):
            return route(DocType.FORM, 'Champs d’identité ou liste structurée de fonctions')
        if (color_fraction >= 0.05 and len(lines) >= 12 and
                sum(len(l) <= 24 for l in lines) >= len(lines)*0.7 and
                confidence is not None and confidence < 0.92):
            return route(DocType.WHITEBOARD, 'Zones colorées, nombreuses annotations courtes et bruitées')
    if not text.strip() or confidence is None or confidence < SEUIL_ESCALADE:
        engine = Engine.GATEWAY_THINKING if quality == 'best' else Engine.GATEWAY_VISION
        return Decision(engine, initial.doc_type, 0.6, 'Sonde CPU vide ou confiance insuffisante')
    return Decision(Engine.RAPIDOCR, initial.doc_type, initial.confidence,
                    'Sonde CPU suffisante, pas de signal fragile' if initial.doc_type == DocType.UNKNOWN else initial.reason)
