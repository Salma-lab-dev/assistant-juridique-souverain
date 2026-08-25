"""
BF5 - Fusionne le gabarit CSV complété (voir generate_question_template.py)
dans le jeu de questions-réponses de référence.

Usage :
    python src/evaluation/merge_question_template.py
"""
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_set_loader import load_test_set  # noqa: E402

QUESTIONS_PATH = Path("data/eval/questions_reference.jsonl")
TEMPLATE_PATH = Path("data/eval/gabarit_questions_a_completer.csv")


def load_existing_ids() -> list[str]:
    if not QUESTIONS_PATH.exists():
        return []
    return [q["id"] for q in load_test_set(QUESTIONS_PATH)]


def next_id_number(existing_ids: list[str]) -> int:
    numbers = [int(i[1:]) for i in existing_ids if i.startswith("q") and i[1:].isdigit()]
    return max(numbers, default=0) + 1


def detect_dialect(sample_path: Path) -> csv.Dialect:
    """Détecte automatiquement le délimiteur du CSV. Excel en localisation
    française enregistre souvent les CSV avec un point-virgule plutôt
    qu'une virgule, ce qui casse un csv.DictReader configuré en dur sur
    la virgule : toute la ligne est alors lue comme une seule colonne,
    et 'question' semble vide même quand le fichier est bien rempli."""
    with open(sample_path, encoding="utf-8-sig") as f:
        sample = f.read(4096)
    try:
        return csv.Sniffer().sniff(sample, delimiters=",;")
    except csv.Error:
        return csv.excel  # repli sur la virgule standard si la détection échoue


def ensure_trailing_newline() -> None:
    """S'assure que le fichier existant se termine par un saut de ligne
    avant d'y ajouter du contenu en mode append — sinon la prochaine
    ligne écrite se retrouve collée à la fin de la dernière ligne
    existante, produisant un objet JSON invalide (deux objets sur une
    même ligne) que json.loads() rejette avec une erreur "Extra data"."""
    if not QUESTIONS_PATH.exists():
        return
    with open(QUESTIONS_PATH, "rb") as f:
        f.seek(0, 2)  # fin du fichier
        if f.tell() == 0:
            return  # fichier vide
        f.seek(-1, 2)
        dernier_octet = f.read(1)
    if dernier_octet != b"\n":
        with open(QUESTIONS_PATH, "a", encoding="utf-8") as f:
            f.write("\n")


def main():
    if not TEMPLATE_PATH.exists():
        print(f"Fichier introuvable : {TEMPLATE_PATH}. Lance d'abord generate_question_template.py.")
        return

    ensure_trailing_newline()
    existing_ids = load_existing_ids()
    next_num = next_id_number(existing_ids)

    dialect = detect_dialect(TEMPLATE_PATH)
    print(f"Délimiteur détecté : {dialect.delimiter!r}")

    nouvelles_questions = []
    lignes_totales = 0
    # encoding="utf-8-sig" : gère aussi le cas où Excel ajoute un BOM en
    # tête de fichier, qui sinon ferait échouer la détection de colonne
    # "numero_article" (lue comme "\ufeffnumero_article").
    with open(TEMPLATE_PATH, encoding="utf-8-sig") as f:
        reader = csv.DictReader(f, dialect=dialect)
        if reader.fieldnames and "question" not in reader.fieldnames:
            print(
                f"⚠ Colonnes détectées : {reader.fieldnames}\n"
                "La colonne 'question' n'a pas été reconnue — vérifie que le fichier n'a pas "
                "été réenregistré avec un autre séparateur ou un autre encodage."
            )
            return

        for row in reader:
            lignes_totales += 1
            question = (row.get("question") or "").strip()
            if not question:
                continue  # ligne laissée vide -> ignorée
            nouvelles_questions.append(
                {
                    "id": f"q{next_num}",
                    "question": question,
                    "type": row["type"].strip() or "reponse",
                    "articles_attendus": [row["numero_article"].strip()],
                    "reponse_attendue_resume": f"(voir article {row['numero_article']} du corpus pour la réponse de référence complète)",
                    "difficulte": row["difficulte"].strip() or "moyenne",
                }
            )
            next_num += 1

    print(f"{lignes_totales} ligne(s) lue(s) dans le gabarit, {len(nouvelles_questions)} avec une question renseignée.")

    if not nouvelles_questions:
        print("Aucune question complétée trouvée dans le gabarit (colonne 'question' vide partout).")
        return

    with open(QUESTIONS_PATH, "a", encoding="utf-8") as f:
        for q in nouvelles_questions:
            f.write(json.dumps(q, ensure_ascii=False) + "\n")

    total = len(existing_ids) + len(nouvelles_questions)
    print(f"{len(nouvelles_questions)} question(s) ajoutée(s) -> {QUESTIONS_PATH} ({total} questions au total)")


if __name__ == "__main__":
    main()