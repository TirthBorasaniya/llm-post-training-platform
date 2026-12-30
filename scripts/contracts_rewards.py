"""Compare GRPO rewards, one of them flawed on purpose, and tell which runs exploit theirs."""

from llmplatform.contracts.rewards_cli import main

if __name__ == "__main__":
    raise SystemExit(main())
