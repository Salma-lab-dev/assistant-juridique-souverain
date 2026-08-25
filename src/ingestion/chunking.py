"""
BF1 - Découpage du corpus en chunks (un chunk = un article), avec
métadonnées de traçabilité juridique (numéro d'article, chapitre, section,
titre, livre, code source, référence légale, pages source).

Stratégie :
1. On recolle le texte de toutes les pages nettoyées en un seul flux
   (un article peut être à cheval sur deux pages).
2. On repère les lignes-repères : "Livre ...", "Titre ...", "Chapitre ...",
   "Section ...", "Article N".
3. On découpe : chaque "Article N" démarre un nouveau chunk qui s'étend
   jusqu'au prochain repère de même niveau ou supérieur.
4. Chaque chunk hérite du dernier Livre/Titre/Chapitre/Section rencontré
   avant lui (contexte hiérarchique), même si ces repères sont sur une
   page antérieure.
"""
import json
import re
from pathlib import Path

INPUT = Path("data/processed/code_du_travail_clean.json")
OUTPUT = Path("data/processed/corpus.jsonl")

CODE_SOURCE = "Code du travail"
REFERENCE_LEGALE = "Loi n° 65-99 relative au Code du travail"

LIVRE_RE = re.compile(r"(?m)^(Livre[^\n]*)$")
TITRE_RE = re.compile(r"(?m)^(Titre[^\n]*)$")
CHAPITRE_RE = re.compile(r"(?m)^(Chapitre[^\n]*)$")
SECTION_RE = re.compile(r"(?m)^(Section[^\n]*)$")
ARTICLE_RE = re.compile(r"(?m)^Article\s+(\d+[a-zA-Z\-]*)\s*$")

# Utilisé en fin de découpe pour retirer les lignes de titre de la
# section/chapitre/titre/livre SUIVANT, qui atterrissent à la fin du
# chunk de l'article courant (elles sont déjà capturées, pour l'article
# suivant, dans les métadonnées livre/titre/chapitre/section — les
# laisser ici ne ferait que polluer l'embedding du chunk courant).
TRAILING_HEADER_RE = re.compile(
    r"(?:\n(?:Livre|Titre|Chapitre|Section)[^\n]*)+\s*$"
)

# Marqueurs indiquant la fin du texte légal proprement dit : au-delà,
# le PDF contient des annexes (table des matières, index...) qui ne font
# pas partie du corpus juridique et ne doivent jamais être rattachées au
# dernier article (sinon son chunk explose en taille et devient inutile
# pour la recherche sémantique).
END_OF_LAW_MARKERS = ["TABLE DES MATIÈRES", "TABLE DES MATIERES"]


def build_full_text(pages: list[dict]) -> tuple[str, dict]:
    """Concatène les pages et retient, pour chaque offset de caractère,
    la page d'origine (pour garder une traçabilité page -> article)."""
    full_text = ""
    offset_to_page = []  # liste de (offset_debut, page_number)
    for page in pages:
        offset_to_page.append((len(full_text), page["page_number"]))
        full_text += page["text"] + "\n"
    return full_text, offset_to_page


def page_at_offset(offset: int, offset_to_page: list[tuple[int, int]]) -> int:
    page = offset_to_page[0][1]
    for start, pnum in offset_to_page:
        if start <= offset:
            page = pnum
        else:
            break
    return page


def find_context_markers(full_text: str):
    """Retourne un dict {niveau: [(offset, titre), ...]} trié par offset."""
    return {
        "livre": [(m.start(), m.group(1).strip()) for m in LIVRE_RE.finditer(full_text)],
        "titre": [(m.start(), m.group(1).strip()) for m in TITRE_RE.finditer(full_text)],
        "chapitre": [(m.start(), m.group(1).strip()) for m in CHAPITRE_RE.finditer(full_text)],
        "section": [(m.start(), m.group(1).strip()) for m in SECTION_RE.finditer(full_text)],
    }


def context_before(offset: int, markers: list[tuple[int, str]]) -> str | None:
    current = None
    for m_offset, title in markers:
        if m_offset < offset:
            current = title
        else:
            break
    return current


def chunk_pages(pages: list[dict]) -> list[dict]:
    """Logique de découpage pure (sans lecture/écriture fichier), pour
    permettre son test unitaire indépendamment du pipeline PDF complet.
    Prend des pages déjà nettoyées (voir cleaning.py) et retourne la
    liste des chunks structurés."""
    full_text, offset_to_page = build_full_text(pages)

    # Coupe tout ce qui suit la première annexe détectée (au-delà du
    # dernier article, qui a produit un chunk anormalement long dans les
    # premiers tests : ~15 000 caractères au lieu de ~500 en moyenne).
    cut_positions = [full_text.find(m) for m in END_OF_LAW_MARKERS if full_text.find(m) != -1]
    if cut_positions:
        cut_at = min(cut_positions)
        full_text = full_text[:cut_at]

    markers = find_context_markers(full_text)

    article_matches = list(ARTICLE_RE.finditer(full_text))

    # Correction d'un artefact d'extraction PDF connu : un appel de note
    # en exposant collé au numéro d'article (ex: "Article 25635" au lieu
    # de "Article 256" suivi d'une note "35"). On vérifie que chaque
    # numéro suit à peu près le précédent ; si un numéro semble trop
    # grand et qu'un préfixe correspond à la suite logique, on tronque
    # et on logue l'anomalie pour vérification manuelle.
    fixed_nums = []
    last_num = 0
    anomalies = []
    for match in article_matches:
        raw = match.group(1)
        fixed = raw
        if raw.isdigit():
            n = int(raw)
            if n != last_num + 1 and len(raw) > 2:
                prefix_len = len(str(last_num + 1))
                prefix = raw[:prefix_len]
                if prefix.isdigit() and int(prefix) == last_num + 1:
                    anomalies.append((raw, prefix))
                    fixed = prefix
                    n = int(prefix)
            last_num = n
        fixed_nums.append(fixed)

    chunks = []
    for i, match in enumerate(article_matches):
        article_num = fixed_nums[i]
        start = match.end()
        end = article_matches[i + 1].start() if i + 1 < len(article_matches) else len(full_text)
        content = full_text[start:end].strip()
        content = TRAILING_HEADER_RE.sub("", content).strip()
        abroge = len(content) < 20  # heuristique : quasi vide => probablement abrogé

        chunks.append(
            {
                "id": f"code_travail_art_{article_num}",
                "code_source": CODE_SOURCE,
                "reference_legale": REFERENCE_LEGALE,
                "numero_article": article_num,
                "livre": context_before(match.start(), markers["livre"]),
                "titre": context_before(match.start(), markers["titre"]),
                "chapitre": context_before(match.start(), markers["chapitre"]),
                "section": context_before(match.start(), markers["section"]),
                "page_source": page_at_offset(match.start(), offset_to_page),
                "abroge": abroge,
                "texte": content
                if not abroge
                else "(Article abrogé — voir note de bas de page correspondante dans le texte officiel.)",
            }
        )
    return chunks, anomalies


def main():
    with open(INPUT, encoding="utf-8") as f:
        pages = json.load(f)

    chunks, anomalies = chunk_pages(pages)

    if anomalies:
        print(f"⚠ {len(anomalies)} numéro(s) d'article corrigé(s) (artefact de note en exposant): {anomalies}")

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT, "w", encoding="utf-8") as f:
        for chunk in chunks:
            f.write(json.dumps(chunk, ensure_ascii=False) + "\n")

    print(f"{len(chunks)} articles découpés -> {OUTPUT}")
    # petit contrôle qualité : chunks vides ou anormalement courts/longs
    lengths = [len(c["texte"]) for c in chunks]
    empty = [c["numero_article"] for c in chunks if len(c["texte"]) < 20]
    print(f"Longueur moyenne: {sum(lengths)//len(lengths)} caractères")
    if empty:
        print(f"⚠ Articles suspects (texte très court): {empty}")


if __name__ == "__main__":
    main()