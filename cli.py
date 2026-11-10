import sys
import fire


class RagCLI:
    def index(
        self,
        max_chunk_size: int = 2000
    ) -> None:
        try:
            print(f"Indexation lancée avec des chunks de taille {max_chunk_size}")
        except Exception as e:
            print(f"Erreur lors de l'indexation : {e}", file=sys.stderr)
            sys.exit(1)

    def search(
        self,
        query: str,
        k: int
    ) -> None:
        try:
            if not query or k <= 0:
                raise ValueError("Requête vide ou k invalide.")
            pass
        except Exception as e:
            print(f"Erreur de recherche : {e}", file=sys.stderr)
            sys.exit(1)

    def search_dataset(
        self,
        dataset_path: str,
        k: int,
        save_directory: str
    ) -> None:
        try:
            pass
        except Exception as e:
            print(f"Erreur : {e}", file=sys.stderr)
            sys.exit(1)

    def answer(
        self,
        query: str,
        k: int
    ) -> None:
        try:
            pass
        except Exception as e:
            print(f"Erreur : {e}", file=sys.stderr)
            sys.exit(1)

    def answer_dataset(
        self,
        student_search_results_path: str,
        save_directory: str
    ) -> None:
        try:
            pass
        except Exception as e:
            print(f"Erreur : {e}", file=sys.stderr)
            sys.exit(1)

    def evaluate(
        self,
        student_search_results_path: str,
        dataset_path: str
    ) -> None:
        try:
            pass
        except Exception as e:
            print(f"Erreur : {e}", file=sys.stderr)
            sys.exit(1)


def main():
    fire.Fire(RagCLI)


if __name__ == '__main__':
    main()
