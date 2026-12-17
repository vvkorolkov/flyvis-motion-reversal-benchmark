"""Prepare the hash-only public timestamp payload for the pre-C2 amendment."""
import argparse
import hashlib
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
INPUTS = (
    "pilot/protocol.md",
    "pilot/predictions/design.json",
    "pilot/predictions/reference_predictions.csv.gz",
    "pilot/predictions/probe-forecasts.json",
)


def git(*args):
    return subprocess.check_output(["git", *args], cwd=REPO)


N1_COMMIT = "75e6a7d6cc32165167ada1988f5a7d37e61437d0"


def is_final_amendment(commit):
    subject, parents = git("show", "-s", "--format=%s%n%P", commit).decode().splitlines()
    return subject.startswith("N2-N6:") and parents == N1_COMMIT


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("revision", help="the full final N2-N6 protocol amendment commit hash")
    args = cli.parse_args()
    if len(args.revision) != 40 or any(c not in "0123456789abcdef" for c in args.revision):
        cli.error("supply the full lowercase Git commit hash")
    commit = git("rev-parse", "--verify", args.revision + "^{commit}").decode().strip()
    if not is_final_amendment(commit):
        cli.error("select the N2-N6 amendment whose sole parent is the N1 acquisition commit")
    print("Pre-C2 protocol amendment")
    print("Git commit:", commit)
    for name in INPUTS:
        content = git("show", f"{commit}:{name}")
        print(f"SHA-256 {hashlib.sha256(content).hexdigest()}  {name}")


if __name__ == "__main__":
    main()
