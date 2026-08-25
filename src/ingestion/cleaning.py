"""
Nettoyage du texte brut extrait du PDF.

Ce qu'on enlève :
- les numéros de page au format "- 21 -"
- les notes de bas de page (lignes qui commencent par "N - ..."),
  qu'on extrait à part plutôt que de les jeter : elles peuvent être
  utiles comme métadonnée complémentaire, mais on ne veut PAS qu'elles
  se retrouvent mélangées au corps du texte d'un article (elles polluent
  l'embedding et donc la recherche).
- les espaces multiples / retours à la ligne parasites dus à la mise en page

Ce qu'on garde tel quel : les titres "Livre", "Titre", "Chapitre",
"Section", "Article N", qui servent de repères au découpage (chunking.py).
"""
import json
import re
from pathlib import Path

INPUT = Path("data/processed/code_du_travail_pages.json")
OUTPUT = Path("data/processed/code_du_travail_clean.json")

PAGE_NUMBER_RE = re.compile(r"(?m)^\s*-\s*\d+\s*-\s*$")
# Ligne qui DEMARRE une note de bas de page (le numéro suivi d'un tiret).
FOOTNOTE_START_RE = re.compile(r"(?m)^(\d+)\s*-\s")
MULTI_SPACE_RE = re.compile(r"[ \t]+")
MULTI_NEWLINE_RE = re.compile(r"\n{2,}")


def clean_page(text: str) -> tuple[str, list[str]]:
    """Retourne (texte_nettoyé, liste_des_notes_de_bas_de_page).

    Les notes de bas de page peuvent s'étaler sur plusieurs lignes (la
    continuation n'a pas de numéro). On ne peut donc pas les repérer
    ligne par ligne : sur ce document, les notes sont TOUJOURS regroupées
    en bloc à la toute fin de la page, après le numéro de page qu'on
    retire d'abord. On détecte donc le début du bloc de notes (première
    ligne "N - ...") et on considère que tout ce qui suit, jusqu'à la fin
    de la page, appartient aux notes — jamais au corps d'un article.
    """
    text = PAGE_NUMBER_RE.sub("", text)

    first_footnote = FOOTNOTE_START_RE.search(text)
    footnotes: list[str] = []
    if first_footnote:
        body = text[: first_footnote.start()]
        footnote_block = text[first_footnote.start():]
        # Découpe le bloc en notes individuelles sur les lignes "N - "
        footnotes = [
            f.strip()
            for f in re.split(r"(?m)(?=^\d+\s*-\s)", footnote_block)
            if f.strip()
        ]
        text = body
    else:
        footnotes = []

    text = MULTI_SPACE_RE.sub(" ", text)
    text = MULTI_NEWLINE_RE.sub("\n", text)
    return text.strip(), footnotes


def main():
    with open(INPUT, encoding="utf-8") as f:
        pages = json.load(f)

    cleaned = []
    for page in pages:
        text, footnotes = clean_page(page["text"])
        cleaned.append(
            {
                "page_number": page["page_number"],
                "text": text,
                "footnotes": footnotes,
            }
        )

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT, "w", encoding="utf-8") as f:
        json.dump(cleaned, f, ensure_ascii=False, indent=2)
    print(f"Nettoyage terminé -> {OUTPUT}")


if __name__ == "__main__":
    main()