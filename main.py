import sys

import config
import orchestrator


def main() -> None:
    question = sys.argv[1] if len(sys.argv) > 1 else input("Question: ")

    try:
        client = config.get_client()
    except RuntimeError as e:
        print(f"Error: {e}")
        sys.exit(1)

    try:
        answer = orchestrator.run(client, question)
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)

    print(answer)


if __name__ == "__main__":
    main()
